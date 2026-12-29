"""Pre-training checks for MK_UNet_PP. Exits non-zero if a check or a budget limit fails.

    python verify_mkunet_pp.py               # everything, including a 1-epoch run on ClinicDB
    python verify_mkunet_pp.py --skip_smoke  # model checks only
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

import torch
from thop import profile

from mkunet_pp import MK_UNet_PP
from model_registry import build_model
from train_polyp import structure_loss

MAX_PARAMS_M = 2.0
MAX_VRAM_GB = 7.0  # "approaching 8 GB"


def check_topology(model):
    """Every node X(i,j), i + j <= 4, has j gates and an MKIRA, and the encoder equals MK_UNet's."""
    assert set(model.nodes) == {f'x{i}_{j}' for j in range(1, 5) for i in range(5 - j)}
    for name, node in model.nodes.items():
        assert len(node.gates) == int(name[-1]) and type(node.mkira).__name__ == 'MKIRA', name

    def encoder(m):
        return {k: tuple(v.shape) for k, v in m.state_dict().items() if k.startswith('encoder')}
    assert encoder(model) == encoder(build_model('MK_UNet'))
    print(f'topology: {len(model.nodes)} nested nodes, {sum(len(n.gates) for n in model.nodes.values())} GAGs, '
          'encoder identical to MK_UNet')


def check_shapes(model, device):
    model.eval()
    with torch.no_grad():
        for size in (256, 352, 448):
            out = model(torch.randn(1, 3, size, size, device=device))
            assert isinstance(out, list) and len(out) == 1 and out[0].shape == (1, 1, size, size)
            print(f'forward (1, 3, {size}, {size}) -> [{tuple(out[0].shape)}] ok')


def check_gradients(device, inits=4):
    """Gradients must be finite for every tensor, and non-zero under at least one of a few initialisations.

    Two zero cases are expected and come from the MK-UNet blocks themselves. Convolution biases that
    feed a BatchNorm (in GAG) have no effect, since BatchNorm removes the mean. And the 2- to 8-unit ReLU
    bottleneck in ChannelAttention can start with every unit off, which depends on the random weights.
    """
    live, names = set(), None
    for seed in range(inits):
        torch.manual_seed(seed)
        model = build_model('MK_UNet_PP').to(device).train()
        x = torch.randn(2, 3, 352, 352, device=device)
        y = (torch.rand(2, 1, 352, 352, device=device) > 0.5).float()
        structure_loss(model(x)[0], y).backward()
        params = dict(model.named_parameters())
        broken = [n for n, p in params.items() if p.grad is None or not p.grad.isfinite().all()]
        assert not broken, f'missing or non-finite gradient: {broken}'
        names = {n for n in params if not ('.gates.' in n and n.endswith('.0.bias'))}
        live |= {n for n in names if params[n].grad.abs().sum() > 0}
        print(f'gradients, init {seed}: all finite; zero in {[n for n in names if params[n].grad.abs().sum() == 0]}')
    assert live == names, f'never a gradient: {sorted(names - live)}'
    print(f'gradients: all {len(names)} tensors that can receive one do')


def check_checkpointing(device):
    """Recomputing nodes to save memory must not change the loss, gradients or BatchNorm statistics."""
    results = []
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    for stages in (0, 2):
        torch.manual_seed(0)
        model = MK_UNet_PP(checkpoint_stages=stages).to(device).double().train()
        x = torch.randn(2, 3, 128, 128, device=device).double()
        y = (torch.rand(2, 1, 128, 128, device=device) > 0.5).double()
        loss = structure_loss(model(x)[0], y)
        loss.backward()
        results.append([loss.detach(), *(p.grad for p in model.parameters()), *(b.double() for b in model.buffers())])
    torch.backends.cudnn.deterministic = False
    diff = max((a - b).abs().max().item() for a, b in zip(*results, strict=True))
    assert diff < 1e-9, diff
    print(f'checkpointing: loss, gradients and BatchNorm statistics unchanged (max difference {diff:.1e})')


def complexity(device):
    rows = []
    for name in ('MK_UNet', 'MK_UNet_PP'):
        row = {'network': name}
        for size in (256, 352):
            model = build_model(name).to(device).eval()  # fresh model: thop leaves counters behind
            true_params = sum(p.numel() for p in model.parameters())
            flops, params = profile(model, inputs=(torch.randn(1, 3, size, size, device=device),), verbose=False)
            row.update({'params_M': f'{true_params / 1e6:.6f}', 'thop_params_M': f'{params / 1e6:.6f}',
                        f'flops_G_{size}': f'{flops / 1e9:.6f}'})
        rows.append(row)
        print(row)
    os.makedirs('results', exist_ok=True)
    with open('results/complexity.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return float(rows[1]['params_M'])


def smoke_test():
    start = time.time()
    r = subprocess.run([sys.executable, '-u', '-W', 'ignore', 'train_polyp.py', '--network', 'MK_UNet_PP',
                        '--dataset_name', 'ClinicDB', '--epoch', '1', '--runs', '1', '--batchsize', '8'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(r.stdout)
    assert r.returncode == 0, r.stderr[-3000:]
    vram = float(re.search(r'([\d.]+) GB reserved', r.stdout).group(1))
    train = float(re.search(r'Total Train Time: ([\d.]+)', r.stdout).group(1))
    print(f'smoke test: {train:.0f} s training, {time.time() - start:.0f} s in all with start-up, val and test, '
          f'peak VRAM {vram:.2f} GB')
    return vram


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip_smoke', action='store_true')
    opt = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = build_model('MK_UNet_PP').to(device)
    check_topology(model)
    check_shapes(model, device)
    check_gradients(device)
    check_checkpointing(device)
    params = complexity(device)
    del model
    torch.cuda.empty_cache()
    vram = 0.0 if opt.skip_smoke else smoke_test()

    if params > MAX_PARAMS_M or vram > MAX_VRAM_GB:
        sys.exit(f'STOP: over budget ({params:.3f}M params, {vram:.2f} GB)')
    print('all checks passed')
