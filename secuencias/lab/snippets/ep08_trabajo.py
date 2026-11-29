import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import contar_combinaciones, scan_blelloch, scan_secuencial
torch.manual_seed(0)
# >>>
print(f"{'T':>6s} {'loop':>7s} {'Hillis-Steele':>14s} {'Blelloch':>9s}")
for T in [8, 1024, 65536]:
    c = contar_combinaciones(T)      # combinaciones (pasos)
    print(f"{T:6d} {c['secuencial']:7d} "
          f"{c['hillis_steele']:8d} ({c['pasos_hs']:2d}) "
          f"{c['blelloch']:6d} ({c['pasos_blelloch']:2d})")
a, b = torch.rand(1000), torch.randn(1000)
err = (scan_blelloch(a, b, dim=0) - scan_secuencial(a, b, dim=0)).abs().max()
print(f"Blelloch vs loop: {err:.1e}")
# <<<
