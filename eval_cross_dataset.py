"""Evaluate any network + checkpoint on any polyp split and report mean Dice and IoU.

    python eval_cross_dataset.py --network MK_UNet_PP --checkpoint path/to/best.pth --datasets ClinicDB ColonDB

mDICE / mIoU follow test_polyp.py step by step (same loader, upsampling, per-image min-max
normalisation, 0.5 threshold, and mask derived from the resized one), so they are comparable with it.

mDICE_native / mIoU_native are a cross-check against the untouched mask file at its true
height x width. test_polyp.py reads PIL's (width, height) as (height, width), so its "original
resolution" is transposed, and its mask has been through a 352x352 resize first.
"""
import argparse
import csv
import os
from datetime import datetime

import cv2
import torch
import torch.nn.functional as F

from model_registry import NETWORKS, build_model, load_checkpoint
from test_polyp import dice_coefficient, iou
from utils.dataloader_polyp import get_loader

DATASETS = ('ClinicDB', 'ColonDB')
FIELDS = ['network', 'trained_on', 'tested_on', 'split', 'domain', 'images', 'mDICE', 'mIoU',
          'mDICE_native', 'mIoU_native', 'img_size', 'checkpoint', 'evaluated_at']


def binarize(logits, size):
    p = F.interpolate(logits, size=size, mode='bilinear', align_corners=False).sigmoid().squeeze()
    p = (p - p.min()) / (p.max() - p.min() + 1e-8)
    return (p >= 0.5).float()


def evaluate(model, data_root, dataset, split, img_size, batchsize=1):
    root = os.path.join(data_root, dataset, split)
    loader = get_loader(image_root=f'{root}/images/', gt_root=f'{root}/masks/', batchsize=batchsize,
                        trainsize=img_size, shuffle=False, split='test', color_image=True)
    mask_files = loader.dataset.gts
    device = next(model.parameters()).device
    model.eval()
    scores = []
    with torch.no_grad():
        for images, gts, shapes, _ in loader:
            out = model(images.to(device))
            out = out[0] if isinstance(out, list) else out
            for i in range(len(images)):
                logits = out[i].unsqueeze(0)

                # test_polyp.py protocol
                size = (int(shapes[0][i]), int(shapes[1][i]))
                gt = F.interpolate(gts[i].unsqueeze(0).float().to(device), size=size, mode='nearest').squeeze()
                pred, gt = binarize(logits, size), (gt >= 0.2).float()

                # untouched mask, true height x width, same foreground rule as the dataloader
                raw = torch.from_numpy(cv2.imread(mask_files[len(scores)], cv2.IMREAD_GRAYSCALE)).to(device)
                raw = (raw > 20 if raw.max() > 127 else raw >= 1).float()
                pred_native = binarize(logits, tuple(raw.shape))

                scores.append([dice_coefficient(pred, gt).item(), iou(pred, gt).item(),
                               dice_coefficient(pred_native, raw).item(), iou(pred_native, raw).item()])
    return torch.tensor(scores, dtype=torch.float64).mean(0).tolist(), len(scores)


def save_row(path, row):
    """Add the row, replacing an earlier evaluation of the same checkpoint on the same split."""
    key = ('checkpoint', 'tested_on', 'split', 'img_size')
    rows = []
    if os.path.exists(path):
        with open(path, newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if any(r[k] != str(row[k]) for k in key)]
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows + [row])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', required=True, choices=list(NETWORKS))
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=DATASETS)
    parser.add_argument('--trained_on', choices=DATASETS, help='default: read from the checkpoint file name')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--img_size', type=int, default=352)
    parser.add_argument('--batchsize', type=int, default=1)
    parser.add_argument('--data_root', default='./data/polyp/target')
    parser.add_argument('--out', default='results/cross_dataset_results.csv')
    opt = parser.parse_args()

    name = os.path.basename(opt.checkpoint)
    trained_on = opt.trained_on or next((d for d in DATASETS if name.startswith(d + '_')), None)
    if trained_on is None:
        raise SystemExit('Cannot read the training dataset from the checkpoint name: pass --trained_on')

    model = load_checkpoint(build_model(opt.network), opt.checkpoint)
    model.to('cuda' if torch.cuda.is_available() else 'cpu')

    for dataset in opt.datasets:
        (dice, miou, dice_n, iou_n), n = evaluate(model, opt.data_root, dataset, opt.split, opt.img_size, opt.batchsize)
        domain = 'in-domain' if dataset == trained_on else 'unseen'
        print(f'{opt.network} | {trained_on} -> {dataset} {opt.split} ({domain}, {n} images) | '
              f'mDICE {dice:.4f} | mIoU {miou:.4f} | native mDICE {dice_n:.4f} | native mIoU {iou_n:.4f}', flush=True)
        save_row(opt.out, dict(zip(FIELDS, [
            opt.network, trained_on, dataset, opt.split, domain, n, f'{dice:.6f}', f'{miou:.6f}', f'{dice_n:.6f}',
            f'{iou_n:.6f}', opt.img_size, name, datetime.now().isoformat(timespec='seconds')])))
