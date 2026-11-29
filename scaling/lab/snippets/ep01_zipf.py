import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

E.preparar_corpus()
# >>>
texto = open(f"{E.DATOS}/corpus.bin", "rb").read().decode("utf-8", "replace")
palabras = re.findall(r"[A-Za-z_]\w*", texto)        # identificadores
conteo = Counter(palabras).most_common()
print(f"{len(palabras):,} palabras, {len(conteo):,} distintas")
for r in [1, 2, 3, 10, 100, 1000]:
    w, f = conteo[r - 1]
    print(f"puesto {r:>4}: {w!r:<12} {f:>7,} veces")

rango = np.arange(1, len(conteo) + 1)
frec = np.array([f for _, f in conteo])
m = (rango >= 10) & (rango <= 10_000)                # el tramo del medio
pend, ord_ = np.polyfit(np.log10(rango[m]), np.log10(frec[m]), 1)
print(f"pendiente en log-log: {pend:.2f}")
# <<<
