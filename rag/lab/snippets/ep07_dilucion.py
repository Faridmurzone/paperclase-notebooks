import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _encoder import embeber
from _chunks import chunks_fijos, respuesta_en, texto_chunk, embeber_cache

Q = embeber([p["texto"] for p in PREGUNTAS])
R = [respuesta_en(p) for p in PREGUNTAS]
# >>>
for tam in [25, 50, 100, 200, 400]:
    ch = chunks_fijos(tam, tam // 2)
    E = embeber_cache([texto_chunk(c) for c in ch])
    S = Q @ E.T                                   # coseno pregunta–chunk
    cos_bueno, cos_mejor = [], []
    for s, (largo, pos) in zip(S, R):
        buenos = [j for j, (i, a, b) in enumerate(ch)
                  if i == largo and all(a <= x < b for x in pos)]
        cos_bueno.append(s[buenos].max())         # el chunk con la respuesta
        cos_mejor.append(np.delete(s, buenos).max())  # el mejor ajeno
    print(f"tam={tam:3d}  con respuesta {np.mean(cos_bueno):.2f}  "
          f"mejor ajeno {np.mean(cos_mejor):.2f}")
# <<<
