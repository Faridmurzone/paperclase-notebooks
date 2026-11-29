import math
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from numpy.polynomial import legendre
from _ssm import hippo_legs
torch.set_default_dtype(torch.float64)
T = 1000
s = torch.arange(T) / T
f = torch.sin(2 * math.pi * 3 * s) + 0.5 * torch.sin(2 * math.pi * 7 * s + 1)   # señal sintética


def reconstruir(c, T):                     # f(s) ≈ Σ cₙ √(2n+1) Pₙ(2s/t − 1)
    x = (torch.arange(T) + 0.5) / T * 2 - 1
    pesos = c * torch.sqrt(2 * torch.arange(len(c)) + 1.0)
    return torch.tensor(legendre.legval(x.numpy(), pesos.numpy()))


# >>>
for N in [4, 8, 16, 32]:
    A, B = hippo_legs(N)                   # matriz HiPPO-LegS, N × N
    I, c = torch.eye(N), torch.zeros(N)    # c: el estado, N números
    for k in range(1, T + 1):              # un paso por muestra de f
        # c' = (A c + B f) / t, discretizado (bilineal)
        c = torch.linalg.solve(I - A / (2 * k),
                               (I + A / (2 * k)) @ c + B * f[k - 1] / k)
    g = reconstruir(c, T)                  # toda la historia, desde c
    err = ((g - f) ** 2).mean().sqrt()
    print(f"N = {N:2d}: error {err:.3f}")
# <<<
