"""ep04 — los pares de entrenamiento salen solo de los documentos; ninguna pregunta de evaluación."""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.dirname(AQUI))            # lab/, para preparar_ep04

import random

from _corpus import PREGUNTAS
from preparar_ep04 import construir_pares

# >>>
pares = construir_pares(random.Random(0))     # un par por documento
print(len(pares), "pares por epoch")
for consulta, doc in pares[:4]:
    print(f"{consulta[:34]:<34} → {doc[:22]}…")
evaluacion = {p["texto"] for p in PREGUNTAS}
print("preguntas de evaluación en los pares:",
      sum(c in evaluacion for c, _ in pares))
# <<<
