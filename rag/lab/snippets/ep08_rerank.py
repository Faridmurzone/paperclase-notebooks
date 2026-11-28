import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import DOCS, PREGUNTAS, texto_doc
from _encoder import embeber, embeddings_corpus, ranking_denso, recall_at_k
from _rerank import puntuar, mrr, ORO, K, rankings

rankings()   # deja el resultado en caché para ep08–ep10 (mismo cálculo que abajo)
# >>>
antes = ranking_denso(embeber([p["texto"] for p in PREGUNTAS]),
                      embeddings_corpus())          # bi-encoder: 167 docs
despues = []
for p, r in zip(PREGUNTAS, antes):
    cand = r[:K]                                    # K = 20 candidatos
    s = puntuar(p["texto"], [texto_doc(DOCS[j]) for j in cand])
    despues.append(np.concatenate([cand[np.argsort(-s, kind="stable")],
                                   r[K:]]))
despues = np.array(despues)

for nombre, R in [("bi-encoder", antes), ("+ reranker", despues)]:
    r1, r3 = recall_at_k(R, ORO, 1), recall_at_k(R, ORO, 3)
    print(f"{nombre:10}  R@1 {r1:.2f}  R@3 {r3:.2f}  MRR@10 {mrr(R):.3f}")
print(f"techo: R@{K} del bi-encoder = {recall_at_k(antes, ORO, K):.2f}")
# <<<
