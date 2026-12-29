import os
import time
import logging
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import CosineAnnealingLR

# Project-specific imports
from model_registry import NETWORKS, build_model
from utils.dataloader_polyp import get_loader
from utils.utils import clip_gradient, adjust_lr, AvgMeter, cal_params_flops

# On Windows, data workers can take longer than PyTorch's default 5 s to exit when the machine is slow
# (on battery, or just after sleep). PyTorch then kills them, which can fail with "Access is denied".
torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 120.0


def structure_loss(pred, mask, w=1):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (w * (wbce + wiou)).mean()

def dice_coefficient(predicted, labels):
    if predicted.device != labels.device:
        labels = labels.to(predicted.device)
    smooth = 1e-6
    predicted_flat = predicted.contiguous().view(-1)
    labels_flat = labels.contiguous().view(-1)
    intersection = (predicted_flat * labels_flat).sum()
    total = predicted_flat.sum() + labels_flat.sum()
    return (2. * intersection + smooth) / (total + smooth)

def iou(predicted, labels):
    if predicted.device != labels.device:
        labels = labels.to(predicted.device)
    smooth = 1e-6
    predicted_flat = predicted.contiguous().view(-1)
    labels_flat = labels.contiguous().view(-1)
    intersection = (predicted_flat * labels_flat).sum()
    union = predicted_flat.sum() + labels_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)

DATASETS = ('ClinicDB', 'ColonDB')

def resolve_dataset(opt):
    """Make dataset_name, train_path and test_path agree, so that run IDs always name the data used."""
    given = [p for p in (opt.train_path, opt.test_path) if p]
    found = {d for p in given for d in DATASETS if d.lower() in p.lower()}
    if opt.dataset_name:
        found.add(opt.dataset_name)
    if not found and not given:
        found = {'ClinicDB'}
    if len(found) != 1:
        raise SystemExit(f"Cannot tell which dataset this is (found {sorted(found)}). Use --dataset_name, "
                         "with --train_path and --test_path from that same dataset.")
    opt.dataset_name = found.pop()
    root = f'./data/polyp/target/{opt.dataset_name}'
    opt.train_path = opt.train_path or f'{root}/train/'
    opt.test_path = opt.test_path or f'{root}/'

def save_state(path, model, optimizer, scheduler, epoch):
    """Save everything needed to continue after this epoch. Written to a temporary file first, so that
    a crash while saving cannot damage the previous state."""
    state = {'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'rng': torch.get_rng_state(),
             'cuda_rng': torch.cuda.get_rng_state_all(), 'best': best, 'best_epoch': best_epoch,
             'test_dice_at_best_val': test_dice_at_best_val, 'test_iou_at_best_val': test_iou_at_best_val,
             'total_train_time': total_train_time, 'dict_plot': dict_plot}
    torch.save(state, path + '.tmp')
    os.replace(path + '.tmp', path)

def test(model, path, dataset, opt):
    data_path = os.path.join(path, dataset)
    image_root = f'{data_path}/images/'
    gt_root = f'{data_path}/masks/'
    model.eval()
    
    test_loader = get_loader(
        image_root=image_root, gt_root=gt_root, 
        batchsize=opt.test_batchsize, trainsize=opt.img_size,
        shuffle=False, split='test', color_image=opt.color_image
    )
    
    DSC, IOU, total_images = 0.0, 0.0, 0
    with torch.no_grad():
        for pack in test_loader:
            images, gts, original_shapes, _ = pack       
            images = images.cuda()
            gts = gts.cuda().float()

            ress = model(images)
            # Take the primary output
            predictions = ress[0] if isinstance(ress, list) else ress
            
            for i in range(len(images)):
                # Note: original_shapes in some loaders is [W, H], in others [H, W]
                # We ensure it matches your specific data loader's return order
                h_orig, w_orig = int(original_shapes[0][i]), int(original_shapes[1][i])
                
                # 1. Prediction Resize (Bilinear for soft maps)
                p = predictions[i].unsqueeze(0)
                pred_resized = F.interpolate(p, size=(h_orig, w_orig), mode='bilinear', align_corners=False)
                pred_resized = pred_resized.sigmoid().squeeze()
                
                # 2. Local Normalization
                pred_resized = (pred_resized - pred_resized.min()) / (pred_resized.max() - pred_resized.min() + 1e-8)
                
                # 3. GT Resize (NEAREST to maintain binary mask integrity)
                g = gts[i].unsqueeze(0)
                gt_resized = F.interpolate(g, size=(h_orig, w_orig), mode='nearest').squeeze()

                #print(pred_resized.shape, gt_resized.shape, g.shape)

                # 4. Binary Thresholding
                input_binary = (pred_resized >= 0.5).float()
                target_binary = (gt_resized >= 0.2).float() 

                # Applying original thresholding (0.5 for pred, 0.2 for target)
                total_images += 1

                DSC += dice_coefficient(input_binary, target_binary).item()
                IOU += iou(input_binary, target_binary).item()

    return DSC / total_images, IOU / total_images, total_images

def train(train_loader, model, optimizer, epoch, opt, model_name):
    model.train()
    global best, best_epoch, test_dice_at_best_val, test_iou_at_best_val, total_train_time, dict_plot
    
    epoch_start = time.time()
    loss_record = AvgMeter()
    size_rates = [0.75, 1, 1.25] 
    total_step = len(train_loader)

    for i, (images, gts) in enumerate(train_loader, start=1):
        for rate in size_rates:            
            optimizer.zero_grad()
            images, gts = Variable(images).cuda(), Variable(gts).float().cuda()
    
            if rate != 1:
                trainsize = int(round(opt.img_size * rate / 32) * 32)
                images = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.interpolate(gts, size=(trainsize, trainsize), mode='nearest')
            
            out = model(images)
            loss = structure_loss(out[0] if isinstance(out, list) else out, gts)
            
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            
            if rate == 1:
                loss_record.update(loss.data, opt.batchsize)
                
        if i % 100 == 0 or i == total_step:
            print(f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}, Loss: {loss_record.show():.4f}')
        
    total_train_time += (time.time() - epoch_start)
    
    # Save Last
    save_path = opt.train_save
    os.makedirs(save_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_path, f"{model_name}-last.pth"))

    # Validation and Testing
    epoch_results = {}
    for ds in ['test', 'val']:
        d_dice, d_iou, _ = test(model, opt.test_path, ds, opt)
        epoch_results[ds] = d_dice
        epoch_results[f'{ds}_iou'] = d_iou
        logging.info(f'Epoch: {epoch}, Dataset: {ds}, Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
        print(f'Epoch: {epoch}, Dataset: {ds}, Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
        dict_plot[ds].append(d_dice)

    # Check if Best Validation Dice
    if epoch_results['val'] > best:
        logging.info(f"### Best Model Saved (Dice improved from {best:.4f} to {epoch_results['val']:.4f}) ###")
        print(f"### Best Model Saved (Dice improved from {best:.4f} to {epoch_results['val']:.4f}) ###")
        best = epoch_results['val']
        best_epoch = epoch
        test_iou_at_best_val = epoch_results['test_iou']
        test_dice_at_best_val = epoch_results['test'] # Track test dice at peak val
        torch.save(model.state_dict(), os.path.join(save_path, f"{model_name}-best.pth"))
    
if __name__ == '__main__':
    # Initial defaults
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', type=str, default='MK_UNet', 
                        choices=list(NETWORKS))
    parser.add_argument('--dataset_name', type=str, default=None, choices=DATASETS,
                        help='default: read from the paths if given, else ClinicDB')
    parser.add_argument('--runs', type=int, default=5, help='number of repeated training runs')
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.0005) # base learning rate is 0.0005 for CosineAnnealingLR and 0.0001 for no scheduler
    parser.add_argument('--batchsize', type=int, default=8)
    parser.add_argument('--test_batchsize', type=int, default=8)
    parser.add_argument('--img_size', type=int, default=352)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--decay_rate', type=float, default=0.1)
    parser.add_argument('--decay_epoch', type=int, default=300)
    parser.add_argument('--color_image', default=True)
    parser.add_argument('--augmentation', default=True)
    parser.add_argument('--train_path', type=str, default=None, help='default: the train split of dataset_name')
    parser.add_argument('--test_path', type=str, default=None, help='default: the folder of dataset_name')
    parser.add_argument('--train_save', type=str, default='') 
    parser.add_argument('--resume', type=str, default=None, metavar='RUN_ID',
                        help='continue an interrupted run from the last epoch it completed')
    opt = parser.parse_args()
    resolve_dataset(opt)
    if opt.resume and opt.runs != 1:
        raise SystemExit('--resume continues one run: use it with --runs 1')

    chosen_net = opt.network

    for run in range(1, opt.runs + 1):
        dict_plot = {'val': [], 'test': []}
        best = 0.0
        best_epoch = 0
        test_dice_at_best_val = 0.0
        test_iou_at_best_val = 0.0
        total_train_time = 0

        timestamp = time.strftime('%Y%m%d-%H%M%S')
        run_id = (f"{opt.dataset_name}_{chosen_net}_bs{opt.batchsize}_lr{opt.lr}_"
                      f"e{opt.epoch}_aug{opt.augmentation}_run{run}_t{timestamp}")
        if opt.resume:
            if opt.resume.rsplit('_t', 1)[0] != run_id.rsplit('_t', 1)[0]:
                raise SystemExit(f'{opt.resume} was trained with other settings than {run_id}')
            run_id = opt.resume
        opt.train_save = f'./model_pth/{run_id}/'
        state_path = f'{opt.train_save}{run_id}-state.pth'
        
        os.makedirs('logs', exist_ok=True)
        os.makedirs(opt.train_save, exist_ok=bool(opt.resume))  # never write into another run's folder
        
        logging.basicConfig(filename=f'logs/train_log_{run_id}.log', level=logging.INFO, 
                            format='[%(asctime)s] %(message)s', force=True)

        # Build model
        channels = NETWORKS[chosen_net][1]
        model = build_model(chosen_net)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        '''if torch.cuda.device_count() > 1:
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            model = nn.DataParallel(model)'''

        model.to(device)

        print(f"Run: {run_id}")
        print(f"Dataset: {opt.dataset_name} | Train: {opt.train_path} | Val/Test: {opt.test_path}")
        print(f"Network: {chosen_net} | Channels: {channels}")
        cal_params_flops(model, opt.img_size, logging)
        optimizer = torch.optim.AdamW(model.parameters(), opt.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=opt.epoch, eta_min=1e-6)

        train_loader = get_loader(
            image_root=f'{opt.train_path}/images/', gt_root=f'{opt.train_path}/masks/',
            batchsize=opt.batchsize, trainsize=opt.img_size, 
            shuffle=True, augmentation=opt.augmentation, split='train', color_image=opt.color_image
        )

        start_epoch = 1
        if opt.resume:
            state = torch.load(state_path, map_location='cpu', weights_only=False)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            best, best_epoch = state['best'], state['best_epoch']
            test_dice_at_best_val = state['test_dice_at_best_val']
            test_iou_at_best_val = state['test_iou_at_best_val']
            total_train_time, dict_plot = state['total_train_time'], state['dict_plot']
            torch.set_rng_state(state['rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
            start_epoch = state['epoch'] + 1
            print(f"Resumed after epoch {state['epoch']}")
            logging.info(f"Resumed after epoch {state['epoch']}")

        for epoch in range(start_epoch, opt.epoch + 1):
            #adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
            train(train_loader, model, optimizer, epoch, opt, run_id)
            scheduler.step()
            save_state(state_path, model, optimizer, scheduler, epoch)
        # FINAL SUMMARY
        
        summary = (f"\n{'='*40}\nFINAL RESULTS: {run_id}\n"
                   f"Best Val Dice: {best:.4f}\n"
                   f"Best Epoch: {best_epoch}\n"
                   f"Test Dice at Best Val: {test_dice_at_best_val:.4f}\n"
                   f"Test IoU at Best Val: {test_iou_at_best_val:.4f}\n"
                   f"Total Train Time: {total_train_time:.2f}s\n"
                   f"Peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB allocated, "
                   f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GB reserved\n{'='*40}")
        print(summary)
        logging.info(summary)
        
        
