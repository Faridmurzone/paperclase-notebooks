"""ep05 — el puntaje BM25 de un término, a mano, contra la clase BM25 de la serie."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math

from _corpus import DOCS, texto_doc
from _encoder import BM25, tokenizar

docs = [texto_doc(d) for d in DOCS]
bm25 = BM25(docs, k1=1.2, b=0.75)
j = next(i for i, d in enumerate(DOCS) if d["titulo"] == "Error del display E-714")
# >>>
w, k1, b = "e-714", 1.2, 0.75
tf = tokenizar(docs[j]).count(w)              # veces en el documento
largo, prom = len(tokenizar(docs[j])), bm25.avgdl
n = bm25.df[w]
idf = math.log((bm25.N - n + 0.5) / (n + 0.5) + 1)
sat = tf * (k1 + 1) / (tf + k1 * (1 - b + b * largo / prom))
print(f"tf={tf}  |d|={largo}  avgdl={prom:.1f}  n={n}")
print(f"IDF={idf:.3f}  saturación={sat:.3f}")
print(f"a mano: {idf * sat:.3f}   clase: {bm25.buscar(w)[j]:.3f}")
# <<<
