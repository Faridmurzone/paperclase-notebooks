import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(0)
Bt, T, di, N, r = 2, 10, 64, 16, 4     # batch, tokens, canales, estado, rango de Δ
x = torch.randn(Bt, T, di)
x_proj = nn.Linear(di, r + 2 * N, bias=False)
dt_proj = nn.Linear(r, di)
A = -torch.arange(1, N + 1.0).repeat(di, 1)          # (di, N), init S4D-Real
# >>>
dt, B, C = x_proj(x).split([r, N, N], dim=-1)  # salen del token
dt = F.softplus(dt_proj(dt))                   # Δ > 0, uno por canal
A_barra = torch.exp(dt[..., None] * A)         # (Bt, T, di, N)
Bx = dt[..., None] * B[:, :, None] * x[..., None]  # ΔBx
h, ys = torch.zeros(Bt, di, N), []
for t in range(T):                             # scan: un paso por token
    h = A_barra[:, t] * h + Bx[:, t]
    ys.append((h * C[:, t, None]).sum(-1))     # yₜ = Cₜ · hₜ
y = torch.stack(ys, 1)
print("Δ:", tuple(dt.shape), " B:", tuple(B.shape))
print("Ā:", tuple(A_barra.shape), " h:", tuple(h.shape))
# <<<
