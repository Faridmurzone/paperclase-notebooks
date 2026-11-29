import json
import os
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# lab/preparar_ep03.py: decode con cache, mejor de 7 corridas
d = json.load(open("datos/ep03.json"))["decode"]
gb = np.array([r["bytes"] / 1e9 for r in d])
ms = np.array([r["t_decode_tok"] * 1000 for r in d])
for r, g, t in zip(d, gb, ms):
    print(f"{r['modelo']} {r['dtype']}: {g:4.2f} GB {t:5.1f} ms")

pend, fijo = np.polyfit(gb, ms, 1)          # t = fijo + pend · GB
print(f"ajuste: {fijo:.1f} ms + {pend:.2f} ms/GB")
print(f"→ lee a {1000 / pend:.0f} GB/s")
# <<<
