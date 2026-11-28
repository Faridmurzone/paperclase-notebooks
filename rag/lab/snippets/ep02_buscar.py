"""ep02 — buscar en los 167 documentos = una multiplicación matriz × vector y ordenar."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from _corpus import DOCS
from _encoder import embeber, embeddings_corpus

# >>>
E = embeddings_corpus()                       # (167, 384), filas de norma 1
pregunta = "Me llegan demasiados mensajes de marketing, ¿cómo hago que paren?"
q = embeber([pregunta])[0]
s = E @ q                                     # 167 cosenos de una vez
orden = np.argsort(-s)                        # de mayor a menor
print("E:", E.shape, " s:", s.shape)
for j in orden[:3]:
    print(f"{s[j]:.2f}  {DOCS[j]['titulo']}")
print(f"mediana de los 167: {np.median(s):.2f}")
# <<<
