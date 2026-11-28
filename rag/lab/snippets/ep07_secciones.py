import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _encoder import embeber
from _chunks import LARGOS, respuesta_en, texto_chunk, embeber_cache, contexto, trae_respuesta

Q = embeber([p["texto"] for p in PREGUNTAS])
R = [respuesta_en(p) for p in PREGUNTAS]
# >>>
def por_secciones(L, i):              # cortar donde cambia la sección
    o, a, out = L["origen"], 0, []
    for b in range(1, len(o) + 1):
        if b == len(o) or o[b] != o[a]:
            out.append((i, a, b)); a = b
    return out

chunks = [c for i, L in enumerate(LARGOS) for c in por_secciones(L, i)]
E = embeber_cache([texto_chunk(c) for c in chunks])
largos = [b - a for _, a, b in chunks]
ok = [trae_respuesta(contexto(np.argsort(-(E @ q)), chunks, 300), r)
      for q, r in zip(Q, R)]
print(f"{len(chunks)} secciones, de {min(largos)} a {max(largos)} palabras")
print(f"la respuesta entra en {np.mean(ok):.0%}")
# <<<
