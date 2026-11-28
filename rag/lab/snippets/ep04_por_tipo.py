"""ep04 — encoder mínimo al azar, entrenado y MiniLM, por tipo de pregunta (recall@1)."""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.dirname(AQUI))            # lab/, para preparar_ep04

import json

from _encoder import embeber
from preparar_ep04 import medir

curva = json.load(open(os.path.join(os.path.dirname(AQUI), "datos", "ep04_curva.json")))
# >>>
al_azar, entrenado = curva["bolsa"][0], curva["bolsa"][-1]   # de preparar_ep04
multi = medir(embeber)
print(f"{'recall@1':<11}{'al azar':>8}{'entrenado':>11}{'encoder':>9}")
filas = [("parafrasis", "parafrasis1"), ("codigo", "codigo1"), ("total", "r1")]
for nombre, k in filas:
    print(f"{nombre:<11}{al_azar[k]:>8.2f}{entrenado[k]:>11.2f}{multi[k]:>9.2f}")
print("capa de transformer, entrenada:", curva["tf"][-1]["r1"])
# <<<
