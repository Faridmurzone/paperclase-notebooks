"""ep08: intensidad aritmética del decode de Qwen2.5-1.5B: cuentas por byte leído, según el batch."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, n_parametros, bytes_kv_teorico

model, tok = cargar("1.5B", torch.float16)
# >>>
N = n_parametros(model)                     # parámetros
pesos = 2 * N                               # bytes en float16
T = 128 + 16                                # tokens en el cache de cada secuencia
print(f"N = {N / 1e9:.2f}e9, pesos {pesos / 2**30:.2f} GiB")
for B in [1, 8, 32, 128]:
    flops = 2 * N * B                       # una suma y un producto por peso
    kv = bytes_kv_teorico(model.config, T, batch=B)
    print(f"B={B:3d}: {flops / 1e9:3.0f} GFLOP / "
          f"{(pesos + kv) / 2**30:.2f} GiB = {flops / (pesos + kv):5.1f}")
# <<<
