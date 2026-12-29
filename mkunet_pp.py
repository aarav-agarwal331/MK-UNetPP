"""MK_UNet_PP: MK-UNet's multi-kernel blocks on a UNet++ nested dense skip grid.

Grid (i = depth, j = position along the skip pathway, i + j <= 4):

    X(0,0) -- X(0,1) -- X(0,2) -- X(0,3) -- X(0,4) -> head
    X(1,0) -- X(1,1) -- X(1,2) -- X(1,3)
    X(2,0) -- X(2,1) -- X(2,2)
    X(3,0) -- X(3,1)
    X(4,0)

X(i,0) are the MK-UNet encoder outputs. For j >= 1:

    g      = Up(X(i+1, j-1))                          projected to stage i's width
    s_k    = GAG(g, X(i,k)),  k = 0 .. j-1            one gate per skip tensor
    X(i,j) = MKIRA(g + Fuse(s_0, ..., s_{j-1}))       Fuse = 1x1 conv + BN (identity if j == 1)
"""
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mkunet_network import (
    ChannelAttention,
    GroupedAttentionGate as GAG,
    SpatialAttention,
    mk_irb_bottleneck as MKIR,
)

__all__ = ['MK_UNet_PP']


class MKIRA(nn.Module):
    """Channel attention -> spatial attention -> MKIR, the order MK_UNet uses in its decoder.

    mkunet_network.py applies these three modules inline in forward() and has no
    MKIRA class, so this only composes the imported blocks.
    """

    def __init__(self, in_c, out_c, ca_ratio, expansion_factor=2, kernel_sizes=(1, 3, 5)):
        super().__init__()
        self.ca = ChannelAttention(in_c, ratio=ca_ratio)
        self.sa = SpatialAttention()
        self.mkir = MKIR(in_c, out_c, 1, 1, expansion_factor=expansion_factor, dw_parallel=True,
                         add=True, kernel_sizes=list(kernel_sizes))

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return self.mkir(x)


class NestedNode(nn.Module):
    """Decoder node X(i,j), fed by X(i+1,j-1) and the j tensors X(i,0) .. X(i,j-1)."""

    def __init__(self, deep_c, c, num_skips, ca_ratio, expansion_factor=2, kernel_sizes=(1, 3, 5), gag_kernel=3):
        super().__init__()
        self.up_proj = nn.Sequential(nn.Conv2d(deep_c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.gates = nn.ModuleList([
            GAG(F_g=c, F_l=c, F_int=c // 2, kernel_size=gag_kernel, groups=c // 2)
            for _ in range(num_skips)
        ])
        self.fuse = nn.Identity() if num_skips == 1 else nn.Sequential(
            nn.Conv2d(num_skips * c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.mkira = MKIRA(c, c, ca_ratio, expansion_factor, kernel_sizes)

    def forward(self, deeper, skips):
        g = F.relu(F.interpolate(self.up_proj(deeper), scale_factor=2, mode='bilinear', align_corners=False))
        gated = [gate(g=g, x=s) for gate, s in zip(self.gates, skips, strict=True)]
        return F.relu(self.mkira(g + self.fuse(torch.cat(gated, dim=1))))


@contextmanager
def frozen_bn_stats(module):
    """Keep BatchNorm running statistics from being updated a second time while a node is recomputed."""
    saved = [(m, m.momentum, m.num_batches_tracked) for m in module.modules() if isinstance(m, nn.BatchNorm2d)]
    for m, _, _ in saved:
        m.momentum, m.num_batches_tracked = 0.0, None
    try:
        yield
    finally:
        for m, momentum, count in saved:
            m.momentum, m.num_batches_tracked = momentum, count


class MK_UNet_PP(nn.Module):
    """checkpoint_stages: nested nodes at depth i < checkpoint_stages drop their activations in the
    forward pass and recompute them in the backward pass. This lowers training memory and does not
    change outputs, gradients or BatchNorm statistics. It has no effect in eval mode.
    """

    CA_RATIOS = (4, 8, 16, 16)  # per decoder stage 0..3, the ratios MK_UNet uses at these widths

    def __init__(self, num_classes=1, in_channels=3, channels=(16, 32, 64, 96, 160), depths=(1, 1, 1, 1, 1),
                 kernel_sizes=(1, 3, 5), expansion_factor=2, gag_kernel=3, checkpoint_stages=2, **kwargs):
        super().__init__()
        self.checkpoint_stages = checkpoint_stages
        # Encoder: same modules, names and order as MK_UNet.
        widths = [in_channels, *channels]
        for i in range(5):
            setattr(self, f'encoder{i + 1}', MKIR(
                widths[i], widths[i + 1], depths[i], 1, expansion_factor=expansion_factor,
                dw_parallel=True, add=True, kernel_sizes=list(kernel_sizes)))

        self.nodes = nn.ModuleDict({
            f'x{i}_{j}': NestedNode(channels[i + 1], channels[i], j, self.CA_RATIOS[i],
                                    expansion_factor, kernel_sizes, gag_kernel)
            for j in range(1, 5) for i in range(5 - j)
        })
        self.out = nn.Conv2d(channels[0], num_classes, kernel_size=1)

    def _node(self, i, j, deeper, skips):
        node = self.nodes[f'x{i}_{j}']
        if self.training and torch.is_grad_enabled() and i < self.checkpoint_stages:
            return checkpoint(node, deeper, skips, use_reentrant=False,
                              context_fn=lambda: (nullcontext(), frozen_bn_stats(node)))
        return node(deeper, skips)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        grid = []  # grid[i] = [X(i,0), X(i,1), ...]
        for i in range(5):
            x = F.max_pool2d(getattr(self, f'encoder{i + 1}')(x), 2, 2)
            grid.append([x])

        for j in range(1, 5):
            for i in range(5 - j):
                grid[i].append(self._node(i, j, grid[i + 1][j - 1], list(grid[i])))

        out = F.interpolate(grid[0][4], scale_factor=2, mode='bilinear', align_corners=False)
        return [self.out(out)]  # list of one logit map, as MK_UNet
