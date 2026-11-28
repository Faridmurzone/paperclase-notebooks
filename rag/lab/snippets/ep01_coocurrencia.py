"""ep01 — matriz de co-ocurrencia: cada palabra = las palabras que la rodean (ventana de 2)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collections import Counter

import numpy as np
from _corpus import DOCS, texto_doc
from _encoder import tokenizar

frases = [tokenizar(texto_doc(d)) for d in DOCS]
# >>>
cooc = Counter()
for f in frases:
    for i, w in enumerate(f):
        for j in range(max(0, i - 2), min(len(f), i + 3)):
            if j != i:
                cooc[w, f[j]] += 1          # w aparece cerca de f[j]
vocab = sorted({w for f in frases for w in f})
M = np.array([[cooc[a, b] for b in vocab] for a in vocab], float)


def coseno(a, b):
    x, y = M[vocab.index(a)], M[vocab.index(b)]
    return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))


print("M:", M.shape)
for a, b in [("naranja", "blanco"), ("acero", "aluminio"), ("naranja", "acero")]:
    print(f"cos({a}, {b}) = {coseno(a, b):.2f}")
# <<<
ctx = ["colores", "disponibles", "cuadro", "rodado"]
for w in ["naranja", "blanco", "acero", "aluminio"]:
    print(w, [int(cooc[w, c]) for c in ctx])
