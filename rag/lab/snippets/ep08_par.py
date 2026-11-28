import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS, POR_ID, DOCS, texto_doc
from _encoder import embeber
from _rerank import puntuar

p = next(p for p in PREGUNTAS if p["id"] == "q023")
rival = next(d for d in DOCS if d["titulo"].startswith("Modelo QX-679"))
# >>>
pregunta = p["texto"]                       # ¿Cuánto pesa la QX-699?
docs = [POR_ID[p["doc"]], rival]            # el correcto y el que ganó antes
textos = [texto_doc(d) for d in docs]

q, E = embeber([pregunta]), embeber(textos)  # bi-encoder: por separado
coseno = (E @ q[0])
logits = puntuar(pregunta, textos)          # cross-encoder: juntos

print(pregunta)
for d, c, s in zip(docs, coseno, logits):
    print(f"{d['titulo'][:22]:22}  coseno {c:.3f}   logit {s:6.2f}")
# <<<
