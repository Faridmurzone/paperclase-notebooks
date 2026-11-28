"""ep05 — recall@k de la búsqueda densa (MiniLM) y de BM25 sobre las 101 preguntas, por tipo."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _corpus import DOCS, PREGUNTAS, texto_doc
from _encoder import (BM25, embeber, embeddings_corpus, ranking_bm25, ranking_denso,
                      recall_at_k)

idx = {d["id"]: i for i, d in enumerate(DOCS)}
# >>>
consultas = [p["texto"] for p in PREGUNTAS]
oro = [idx[p["doc"]] for p in PREGUNTAS]
r_denso = ranking_denso(embeber(consultas), embeddings_corpus())
r_bm25 = ranking_bm25(BM25([texto_doc(d) for d in DOCS]), consultas)
print("            densa       BM25")
print("tipo       @1   @10    @1   @10")
for t in ["parafrasis", "codigo", "largo", "todas"]:
    s = [i for i, p in enumerate(PREGUNTAS) if t in (p["tipo"], "todas")]
    o = [oro[i] for i in s]
    d1, d10 = (recall_at_k(r_denso[s], o, k) for k in (1, 10))
    b1, b10 = (recall_at_k(r_bm25[s], o, k) for k in (1, 10))
    print(f"{t[:7]:<8}{d1:5.2f}{d10:6.2f}{b1:6.2f}{b10:6.2f}")
# <<<
