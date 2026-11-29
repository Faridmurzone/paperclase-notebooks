import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import combinar, scan_secuencial
torch.manual_seed(0)
# >>>
def scan_paralelo(a, b):             # Hillis-Steele sobre la dimensión 0
    salto, pasos = 1, 0
    while salto < len(a):            # ⌈log₂ T⌉ vueltas
        antes = (a[:-salto], b[:-salto])        # el de t − salto
        a_n, b_n = combinar(antes, (a[salto:], b[salto:]))
        a = torch.cat([a[:salto], a_n])          # todas las t a la vez
        b = torch.cat([b[:salto], b_n])
        salto, pasos = salto * 2, pasos + 1
    return b, pasos

a, b = torch.rand(1000, 64), torch.randn(1000, 64)   # T = 1000, 64 canales
h_par, pasos = scan_paralelo(a, b)
h_loop = scan_secuencial(a, b, dim=0)
print(f"pasos: loop {len(a)}, paralelo {pasos}")
print(f"máx |paralelo − loop| = {(h_par - h_loop).abs().max():.1e}")
# <<<
