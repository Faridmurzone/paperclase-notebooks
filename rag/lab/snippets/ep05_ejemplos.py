"""ep05 — dos preguntas, el primer resultado de cada buscador."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from _corpus import DOCS, texto_doc
from _encoder import BM25, embeber, embeddings_corpus

E = embeddings_corpus()
bm25 = BM25([texto_doc(d) for d in DOCS])
# >>>
preguntas = ["¿Cuánto pesa la QX-745?",
             "Me llegan demasiados mensajes de marketing, ¿cómo hago que paren?"]
for q in preguntas:
    denso = DOCS[int(np.argmax(E @ embeber([q])[0]))]["titulo"]
    lexico = DOCS[int(np.argmax(bm25.buscar(q)))]["titulo"]
    print(q[:44] + ("…" if len(q) > 44 else ""))
    print("   denso:", denso)
    print("   BM25: ", lexico)
# <<<
