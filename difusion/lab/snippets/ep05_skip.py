import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from _unet import UNetChica, emb_tiempo

# >>>
torch.manual_seed(0)
red = UNetChica()
x, t = torch.randn(16, 1, 8, 8), torch.randint(1, 1001, (16,))
e = red.t_mlp(emb_tiempo(t, 32))               # time embedding (16, 128)
h0 = red.baja1(red.entrada(x), e)             # (16, 32, 8, 8): guardado
h1 = red.baja2(red.reduce1(h0), e)            # (16, 64, 4, 4): guardado
h = red.medio(red.reduce2(h1), e)             # (16, 64, 2, 2)
h = F.interpolate(h, scale_factor=2)          # (16, 64, 4, 4)
h = torch.cat([h, h1], dim=1)                 # skip: se pegan canales
print("después del cat:", tuple(h.shape))
h = red.sube2(h, e)
print("después de sube2:", tuple(h.shape))
print("números en el cuello:", 64 * 2 * 2, "· en la imagen:", 8 * 8)
# <<<
