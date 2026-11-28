"""ep03 — el mismo corpus en castellano con dos encoders: all-MiniLM-L6-v2 (entrenado en inglés) y el multilingüe."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from _corpus import DOCS, PREGUNTAS, texto_doc
from _encoder import embeber, embeddings_corpus, ranking_denso, recall_at_k

idx = {d["id"]: i for i, d in enumerate(DOCS)}
oro = [idx[p["doc"]] for p in PREGUNTAS]
preguntas = [p["texto"] for p in PREGUNTAS]
docs = [texto_doc(d) for d in DOCS]
TIPOS = ["parafrasis", "codigo", "todas"]
sel = {t: [i for i, p in enumerate(PREGUNTAS) if t in (p["tipo"], "todas")] for t in TIPOS}


def embeber_con(nombre, textos):
    """El mismo mean pooling + normalización, con otro modelo."""
    tok, mod = AutoTokenizer.from_pretrained(nombre), AutoModel.from_pretrained(nombre).eval()
    b = tok(textos, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        h = mod(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).float()
    return F.normalize((h * m).sum(1) / m.sum(1), dim=-1).numpy()


# >>>
ingles = "sentence-transformers/all-MiniLM-L6-v2"
Q_en, D_en = embeber_con(ingles, preguntas), embeber_con(ingles, docs)
r_en = ranking_denso(Q_en, D_en)
r_ml = ranking_denso(embeber(preguntas), embeddings_corpus())   # multilingüe
print("recall@1      paráf.  códigos  total")
for nombre, r in [("inglés", r_en), ("multilingüe", r_ml)]:
    v = [recall_at_k(r[sel[t]], [oro[i] for i in sel[t]], 1) for t in TIPOS]
    print(f"{nombre:<12}" + "".join(f"{x:>8.2f}" for x in v))
q = "¿Qué ropa les da la empresa a los trabajadores?"
for nombre, r in [("inglés", r_en), ("multilingüe", r_ml)]:
    i = preguntas.index(q)
    print(f"{nombre}: {DOCS[r[i][0]]['titulo']}")
# <<<
