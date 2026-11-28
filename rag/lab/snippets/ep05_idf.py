"""ep05 — IDF en el corpus: las palabras raras pesan más que las comunes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _corpus import DOCS, texto_doc
from _encoder import BM25

bm25 = BM25([texto_doc(d) for d in DOCS])
# >>>
N = bm25.N                                   # 167 documentos
for w in ["de", "bici", "garantía", "qx-745", "e-714"]:
    n = bm25.df.get(w, 0)                    # en cuántos aparece
    print(f"{w:<9} aparece en {n:>3} de {N}   IDF = {bm25.idf(w):.2f}")
# <<<
