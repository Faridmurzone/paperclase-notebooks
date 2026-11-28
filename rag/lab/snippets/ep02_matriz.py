"""ep02 — matriz de cosenos entre 4 preguntas y 4 documentos del corpus (embeddings de MiniLM)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _corpus import POR_ID, PREGUNTAS, texto_doc
from _encoder import embeber

elegidas = [p for p in PREGUNTAS if p["tipo"] == "parafrasis"]
temas = ["Limpieza", "Cascos", "Envíos internacionales", "Seguridad en el taller"]
pares = [next(p for p in elegidas if POR_ID[p["doc"]]["titulo"] == t) for t in temas]
# >>>
preguntas = [p["texto"] for p in pares]
docs = [texto_doc(POR_ID[p["doc"]]) for p in pares]
Q = embeber(preguntas)          # (4, 384), cada fila de norma 1
D = embeber(docs)               # (4, 384)
S = Q @ D.T                     # (4, 4): coseno de cada par
print("Q:", Q.shape, " D:", D.shape, " S:", S.shape)
for t, fila in zip(temas, S):
    print(f"{t[:11]:<11}", " ".join(f"{x:5.2f}" for x in fila))
print("cada fila elige su documento:", (S.argmax(1) == range(4)).all())
# <<<
