"""Reranker compartido por ep08–ep10. Dueño: rag-b.
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingüe, entrenado en mMARCO: MS MARCO traducido): lee (pregunta, documento) juntos y
devuelve un logit de relevancia. rankings() cachea en lab/datos los rankings antes/después para las 101 preguntas."""
import os
import tempfile

import numpy as np
from _corpus import DOCS, PREGUNTAS, POR_ID, firma, texto_doc
from _encoder import DATOS, embeber, embeddings_corpus, ranking_denso

CROSS = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
K = 20                       # candidatos que trae el bi-encoder y reordena el cross-encoder
_m = {}
IDX = {d["id"]: i for i, d in enumerate(DOCS)}
ORO = [IDX[p["doc"]] for p in PREGUNTAS]


def cargar_cross():
    if "m" not in _m:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(0)
        _m["m"] = (AutoTokenizer.from_pretrained(CROSS), AutoModelForSequenceClassification.from_pretrained(CROSS).eval())
    return _m["m"]


def puntuar(pregunta, textos):
    """Un logit por documento: el cross-encoder lee [CLS] pregunta [SEP] documento [SEP]."""
    import torch
    tok, mod = cargar_cross()
    x = tok([pregunta] * len(textos), list(textos), padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        return mod(**x).logits[:, 0].numpy()


def rankings():
    """(antes, después): rankings (101, 167) de índices de DOCS. Después = top-K reordenado por el cross-encoder."""
    ruta = os.path.join(DATOS, f"ep08_rankings_{firma()}_K{K}.npz")
    if os.path.exists(ruta):
        z = np.load(ruta)
        return z["antes"], z["despues"]
    antes = ranking_denso(embeber([p["texto"] for p in PREGUNTAS]), embeddings_corpus())
    despues = []
    for p, r in zip(PREGUNTAS, antes):
        s = puntuar(p["texto"], [texto_doc(DOCS[j]) for j in r[:K]])
        despues.append(np.concatenate([r[:K][np.argsort(-s, kind="stable")], r[K:]]))
    despues = np.array(despues)
    fd, tmp = tempfile.mkstemp(dir=DATOS, suffix=".npz")
    with os.fdopen(fd, "wb") as f:
        np.savez(f, antes=antes, despues=despues)
    os.replace(tmp, ruta)
    return antes, despues


def mrr(ranking, oro=ORO, hasta=10):
    return float(np.mean([1 / (list(r[:hasta]).index(o) + 1) if o in r[:hasta] else 0.0 for r, o in zip(ranking, oro)]))
