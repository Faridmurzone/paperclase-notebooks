import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _encoder import embeber
from _chunks import LARGOS, partir, respuesta_en, texto_chunk, embeber_cache

Q = embeber([p["texto"] for p in PREGUNTAS])           # 101 preguntas
R = [respuesta_en(p) for p in PREGUNTAS]               # dónde está cada respuesta
# >>>
def evaluar(tam, solape, B=300):
    chunks = [(i, a, b) for i, L in enumerate(LARGOS)
              for a, b in partir(L["palabras"], tam, solape)]
    E = embeber_cache([texto_chunk(c) for c in chunks])
    aciertos = 0
    for q, (largo, pos) in zip(Q, R):
        cubre, resto = set(), B                  # presupuesto: B palabras
        for j in np.argsort(-(E @ q)):           # del más parecido al menos
            i, a, b = chunks[j]
            b = min(b, a + resto); resto -= b - a
            if i == largo: cubre |= set(range(a, b))
            if resto <= 0: break
        aciertos += pos <= cubre                 # ¿entró toda la respuesta?
    return aciertos / len(Q), len(chunks)

acc, n = evaluar(tam=50, solape=0)
print(f"{n} chunks de 50 palabras: la respuesta entra en {acc:.0%}")
# <<<
