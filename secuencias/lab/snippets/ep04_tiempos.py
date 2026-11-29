"""ep04: costo de UN token nuevo: softmax contra n keys guardadas, o linear attention con su estado S (d = 64)."""
import statistics
import time

import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(4)
d = 64
def medir(f, rep=50):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return 1e6 * statistics.median(ts)    # microsegundos
# >>>
q, k, v = torch.randn(d), torch.randn(d), torch.randn(d)
S, z = torch.zeros(d, d), torch.zeros(d)
phi = lambda t: F.elu(t) + 1

def paso_lineal():                        # no depende de n
    global S, z
    S = S + torch.outer(phi(k), v); z = z + phi(k)
    return (phi(q) @ S) / (phi(q) @ z)

for n in [1_000, 10_000, 100_000]:
    K, V = torch.randn(n, d), torch.randn(n, d)
    soft = medir(lambda: (K @ q / 8).softmax(-1) @ V)
    lin = medir(paso_lineal)
    print(f"n={n:7d}  softmax {soft:7.1f} µs   lineal {lin:5.1f} µs")
# <<<
