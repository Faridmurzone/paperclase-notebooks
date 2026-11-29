"""ep01: solo la cuenta de atención de un token nuevo contra n keys (una capa de pythia-160m: 12 heads de 64)."""
import statistics
import time

import torch

torch.manual_seed(0)
torch.set_num_threads(4)
# >>>
heads, d_head = 12, 64
for n in [2_048, 8_192, 32_768, 131_072]:
    K = torch.randn(heads, n, d_head)       # la cache de una capa
    V = torch.randn(heads, n, d_head)
    q = torch.randn(heads, 1, d_head)       # el token nuevo
    tiempos = []
    for _ in range(20):
        t0 = time.perf_counter()
        a = (q @ K.transpose(1, 2) / 8).softmax(-1)
        salida = a @ V
        tiempos.append(time.perf_counter() - t0)
    ms = 1000 * statistics.median(tiempos)
    print(f"n={n:7d}  {ms:6.2f} ms por token   {ms / n * 1e6:5.1f} ns por key")
# <<<
