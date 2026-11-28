"""ep03 — promediar la tabla de embeddings (sin transformer) contra MiniLM completo, en las 101 preguntas."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from _corpus import DOCS, PREGUNTAS, texto_doc
from _encoder import cargar, embeber, embeddings_corpus, ranking_denso, recall_at_k

tok, modelo = cargar()
idx = {d["id"]: i for i, d in enumerate(DOCS)}
oro = [idx[p["doc"]] for p in PREGUNTAS]
preguntas = [p["texto"] for p in PREGUNTAS]
docs = [texto_doc(d) for d in DOCS]
# >>>
W = modelo.embeddings.word_embeddings.weight.detach()


def bolsa(textos):                    # promedio de filas de la tabla
    out = []
    for t in textos:
        ids = tok(t, truncation=True, max_length=256)["input_ids"][1:-1]
        out.append(F.normalize(W[ids].mean(0), dim=0).numpy())
    return np.stack(out)


r_bolsa = ranking_denso(bolsa(preguntas), bolsa(docs))
r_completo = ranking_denso(embeber(preguntas), embeddings_corpus())
for k in [1, 5]:
    print(f"recall@{k}: tabla promediada {recall_at_k(r_bolsa, oro, k):.2f}"
          f"   completo {recall_at_k(r_completo, oro, k):.2f}")
# <<<
