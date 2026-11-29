import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import S4D
torch.manual_seed(0)
torch.set_num_threads(4)
torch.set_grad_enabled(False)
capa = S4D(64, n_estado=16)               # 64 canales, 16 números de estado c/u


def medir(f, rep=3):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[rep // 2]           # mediana


# >>>
for T in [1024, 4096, 16384]:
    u = torch.randn(1, 64, T)
    t_rec = medir(lambda: capa.ssm(u, modo="recurrente"))  # T pasos
    t_fft = medir(lambda: capa.ssm(u, modo="fft"))         # kernel + FFT
    print(f"T = {T:5d}: loop {t_rec * 1e3:6.0f} ms   "
          f"FFT {t_fft * 1e3:5.1f} ms   ({t_rec / t_fft:.0f}×)")
# <<<
