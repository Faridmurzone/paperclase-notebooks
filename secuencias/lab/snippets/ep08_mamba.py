import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
import torch
from _ssm import Mamba
torch.manual_seed(0)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
# >>>
capa = Mamba(64, n_estado=16)        # 128 canales internos × 16 de estado
def medir(modo, x, rep=5):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); y = capa(x, modo_scan=modo)
        ts.append(time.perf_counter() - t0)
    return y, sorted(ts)[rep // 2]                 # mediana

for T in [256, 1024, 4096]:
    x = torch.randn(1, T, 64)
    y_s, t_s = medir("secuencial", x)
    y_p, t_p = medir("paralelo", x)
    print(f"T = {T:4d}: loop {t_s * 1e3:3.0f} ms  paralelo {t_p * 1e3:3.0f} ms"
          f"  dif {(y_s - y_p).abs().max():.0e}")
# <<<
