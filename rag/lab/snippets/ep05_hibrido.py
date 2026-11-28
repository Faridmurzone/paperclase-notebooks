"""ep05 — fusión por rangos (reciprocal rank fusion) de denso + BM25."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from _corpus import DOCS, PREGUNTAS, texto_doc
from _encoder import (BM25, embeber, embeddings_corpus, ranking_bm25, ranking_denso,
                      recall_at_k)

idx = {d["id"]: i for i, d in enumerate(DOCS)}
consultas = [p["texto"] for p in PREGUNTAS]
oro = [idx[p["doc"]] for p in PREGUNTAS]
r_denso = ranking_denso(embeber(consultas), embeddings_corpus())
r_bm25 = ranking_bm25(BM25([texto_doc(d) for d in DOCS]), consultas)
tipos = ["parafrasis", "codigo", "todas"]
sel = {t: [i for i, p in enumerate(PREGUNTAS) if t in (p["tipo"], "todas")]
       for t in tipos}
# >>>
def puesto(ranking):                 # puesto 1, 2, … de cada documento
    p = np.empty_like(ranking)
    p[np.arange(len(ranking))[:, None], ranking] = np.arange(1, ranking.shape[1] + 1)
    return p


k = 60
rrf = 1 / (k + puesto(r_denso)) + 1 / (k + puesto(r_bm25))
r_hib = np.argsort(-rrf, axis=1, kind="stable")
print("recall@1  paráf  cód  todas  @10")
for nombre, r in [("denso", r_denso), ("BM25", r_bm25), ("híbrido", r_hib)]:
    v = [recall_at_k(r[sel[t]], [oro[i] for i in sel[t]], 1) for t in tipos]
    v.append(recall_at_k(r, oro, 10))
    print(f"{nombre:<9}" + " ".join(f"{x:5.2f}" for x in v))
# <<<
