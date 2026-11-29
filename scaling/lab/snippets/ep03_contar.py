import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

# >>>
L, d = 4, 128
modelo = E.GPT(n_layer=L, d_model=d, n_head=4)
grupos = defaultdict(int)
for nombre, p in modelo.named_parameters():    # p. ej. bloques.0.qkv.weight
    if nombre.startswith(("wte", "wpe")):
        g = "embeddings (no cuentan)"
    elif "ln" in nombre:
        g = "LayerNorm"
    elif nombre.endswith("bias"):
        g = "sesgos"
    else:
        g = nombre.split(".")[-2] + " (pesos)"   # qkv, proj, fc, out
    grupos[g] += p.numel()
for g, n in grupos.items():
    print(f"{g:<24}{n:>9,}")
N = E.contar_N(modelo)
print(f"N = {N:,}   12·L·d² = {12 * L * d * d:,}")
# <<<
