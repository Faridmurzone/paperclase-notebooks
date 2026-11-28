import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

# >>>
M, n = 16, 20_000
rng = np.random.default_rng(0)
u = rng.random(n)                            # uniforme en (0, 1)
nivel = np.floor(-np.log(u) / np.log(M)).astype(int)

for l in range(nivel.max() + 1):
    print(f"capa {l}: {np.sum(nivel >= l):6,d} nodos")
print(f"P(nivel ≥ 1) = 1/M = {1 / M:.4f}")
print(f"medido:            {np.mean(nivel >= 1):.4f}")
# <<<
