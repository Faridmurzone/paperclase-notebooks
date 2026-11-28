import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _encoder import embeber
from _chunks import chunks_fijos, respuesta_en, texto_chunk, embeber_cache, contexto, trae_respuesta

Q = embeber([p["texto"] for p in PREGUNTAS])
R = [respuesta_en(p) for p in PREGUNTAS]


def evaluar(tam, solape, B=300):  # la misma función de ep07_evaluar, con helpers
    ch = chunks_fijos(tam, solape)
    E = embeber_cache([texto_chunk(c) for c in ch])
    return np.mean([trae_respuesta(contexto(np.argsort(-(E @ q)), ch, B), r) for q, r in zip(Q, R)])
# >>>
print("tam    sin solape   solape 50 %")
for tam in [25, 50, 100, 200, 400]:
    print(f"{tam:4d}      {evaluar(tam, 0):5.0%}       "
          f"{evaluar(tam, tam // 2):5.0%}")
print(f"entero    {evaluar(10_000, 0):5.0%}")    # un vector por documento
# <<<
