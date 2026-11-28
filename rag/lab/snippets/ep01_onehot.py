"""ep01 — one-hot: cada palabra del corpus es un vector con un solo 1."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from _corpus import DOCS, texto_doc
from _encoder import tokenizar

# >>>
palabras = sorted({w for d in DOCS for w in tokenizar(texto_doc(d))})
idx = {w: i for i, w in enumerate(palabras)}
V = len(palabras)


def one_hot(w):
    v = np.zeros(V)
    v[idx[w]] = 1.0
    return v


bici = one_hot("bici")
bicicleta = one_hot("bicicleta")
acero = one_hot("acero")
print("vocabulario:", V, "palabras")
print("bici: un 1 en la posición", idx["bici"], "de", V)
print("bici · bici      =", bici @ bici)
print("bici · bicicleta =", bici @ bicicleta)
print("bici · acero     =", bici @ acero)
# <<<
