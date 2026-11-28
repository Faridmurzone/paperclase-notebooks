import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from _unet import UNetChica

# >>>
torch.manual_seed(0)

def campo(f):
    x = torch.randn(1, 1, 8, 8, requires_grad=True)
    y = f(x)
    i = y.shape[-1] // 2                         # un píxel del centro
    y[0, :, i, i].sum().backward()
    return int((x.grad.abs() > 0).sum())         # cuántos píxeles lo afectan

conv = lambda s=1: nn.Conv2d(1, 1, 3, stride=s, padding=1)
for n in (1, 2, 3):
    print(f"{n} conv 3×3:", campo(nn.Sequential(*[conv() for _ in range(n)])), "de 64")
print("conv, conv/2, conv/2:", campo(nn.Sequential(conv(), conv(2), conv(2))), "de 64")
print("U-Net entera:", campo(lambda x: UNetChica()(x, torch.tensor([500]))), "de 64")
# <<<
