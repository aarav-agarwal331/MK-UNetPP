"""Network names, widths and checkpoint loading shared by the train, test and eval scripts."""
import torch

from mkunet_network import MK_UNet
from mkunet_pp import MK_UNet_PP

NETWORKS = {
    'MK_UNet_T':  (MK_UNet, [4, 8, 16, 24, 32]),
    'MK_UNet_S':  (MK_UNet, [8, 16, 32, 48, 80]),
    'MK_UNet':    (MK_UNet, [16, 32, 64, 96, 160]),
    'MK_UNet_M':  (MK_UNet, [32, 64, 128, 192, 320]),
    'MK_UNet_L':  (MK_UNet, [64, 128, 256, 384, 512]),
    'MK_UNet_PP': (MK_UNet_PP, [16, 32, 64, 96, 160]),
}


def build_model(name, num_classes=1, in_channels=3):
    cls, channels = NETWORKS[name]
    return cls(num_classes=num_classes, in_channels=in_channels, channels=channels)


def load_checkpoint(model, path):
    """Strict load. thop's profiling counters, which train_polyp.py leaves in the state dict, are dropped."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {k: v for k, v in state.items() if k.split('.')[-1] not in ('total_ops', 'total_params')}
    model.load_state_dict(state, strict=True)
    return model
