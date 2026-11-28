import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _encoder import embeber
from _chunks import (chunks_fijos, chunks_secciones, respuesta_en, texto_chunk,
                     embeber_cache, contexto, trae_respuesta)

p = next(p for p in PREGUNTAS if p["id"] == "q082")   # una pregunta de políticas
q, r = embeber([p["texto"]])[0], respuesta_en(p)
# >>>
print("P:", p["texto"])
for nombre, ch in [("entero", chunks_fijos(10_000, 0)),
                   ("secciones", chunks_secciones())]:
    E = embeber_cache([texto_chunk(c) for c in ch])
    orden = np.argsort(-(E @ q))
    ctx = contexto(orden, ch, 300)              # lo que iría al prompt
    print(f"{nombre:9} 1º: {texto_chunk(ch[orden[0]])[:44]}…")
    print(f"{'':9} ¿trae la respuesta? {trae_respuesta(ctx, r)}")
# <<<
