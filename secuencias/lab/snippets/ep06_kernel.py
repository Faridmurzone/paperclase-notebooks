import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import a_s4d, conv_fft
torch.manual_seed(0)
d, m, T = 4, 8, 512                       # 4 canales, 8 modos complejos, 512 pasos
A = a_s4d(m, "lin").repeat(d, 1)          # S4D-Lin: Aₙ = −½ + iπn
dt = torch.tensor([0.001, 0.01, 0.03, 0.1])[:, None]
C = torch.randn(d, m, dtype=torch.cfloat)
x = torch.randn(1, d, T)
# >>>
A_barra = torch.exp(dt * A)               # ZOH, elemento a elemento
B_barra = (A_barra - 1) / A               # B = 1
# el kernel: Kₗ = 2·Re(Σₙ Cₙ B̄ₙ Āₙˡ)   (Vandermonde)
V = torch.exp(torch.log(A_barra)[..., None] * torch.arange(T))
K = 2 * torch.einsum("dm,dmt->dt", C * B_barra, V).real
y_conv = conv_fft(x, K)                   # modo convolución (FFT)

h = torch.zeros(1, d, m, dtype=torch.cfloat)
y_rec = []
for t in range(T):                        # modo recurrente
    h = A_barra * h + B_barra * x[:, :, t, None]
    y_rec.append(2 * (C * h).sum(-1).real)
y_rec = torch.stack(y_rec, -1)
print("K:", tuple(K.shape), " y:", tuple(y_conv.shape))
print(f"máx |conv − recurrente| = {(y_conv - y_rec).abs().max():.1e}")
# <<<
