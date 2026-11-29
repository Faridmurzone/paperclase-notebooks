"""ep05: la convolution larga, de golpe, con la FFT; comparada con el loop de la recurrencia (L = 4096)."""
import statistics
import time

import torch

torch.manual_seed(0)
torch.set_num_threads(4)
L, N, delta = 4096, 16, 0.01
A = -torch.linspace(0.5, 20, N)
B, C = torch.randn(N), torch.randn(N)
A_bar = torch.exp(delta * A)
B_bar = (A_bar - 1) / A * B
K = (C * B_bar * A_bar ** torch.arange(L)[:, None]).sum(-1)
x = torch.randn(L)
def medir(f, rep=5):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return r, 1000 * statistics.median(ts)
# >>>
def por_fft():                                   # convolution en n·log n
    Kf = torch.fft.rfft(K, n=2 * L)              # relleno con ceros: 2L
    xf = torch.fft.rfft(x, n=2 * L)
    return torch.fft.irfft(Kf * xf, n=2 * L)[:L]

def por_loop():                                  # L pasos, uno tras otro
    h, ys = torch.zeros(N), []
    for xk in x:
        h = A_bar * h + B_bar * xk
        ys.append((C * h).sum())
    return torch.stack(ys)

y_fft, t_fft = medir(por_fft)
y_loop, t_loop = medir(por_loop)
print(f"FFT  {t_fft:7.2f} ms    loop {t_loop:7.1f} ms")
print(f"diferencia máxima: {(y_fft - y_loop).abs().max().item():.1e}")
# <<<
