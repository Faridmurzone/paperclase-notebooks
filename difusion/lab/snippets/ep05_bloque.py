import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from _unet import UNetChica, emb_tiempo

# >>>
torch.manual_seed(0)
red = UNetChica()
b = red.baja2                                  # un BloqueRes: 32 → 64
t = torch.tensor([10, 900])
e = red.t_mlp(emb_tiempo(t, 32))               # (2, 128)
x = torch.randn(1, 32, 4, 4).repeat(2, 1, 1, 1)  # la MISMA entrada
h = b.c1(F.silu(b.n1(x)))                      # conv: (2, 64, 4, 4)
suma = b.e(e)                                  # Linear 128 → 64: (2, 64)
h = h + suma[:, :, None, None]                 # un número por canal
print("e:", tuple(e.shape), "· suma:", tuple(suma.shape))
print("h:", tuple(h.shape))
print(f"misma x, t=10 vs t=900: diferencia {(h[0] - h[1]).abs().mean():.3f}")
# <<<
