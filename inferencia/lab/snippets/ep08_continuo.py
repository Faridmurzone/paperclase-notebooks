"""ep08: static batching contra continuous batching, simulado paso a paso con largos de respuesta sintéticos.
El tiempo de cada paso sale de la medición real de ep08 (Qwen2.5-1.5B, batch 8, fp16, MPS)."""
import json
import os
import random

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep08.json")))
ms = next(f["ms_paso"] for f in d["res"]["1.5B"] if f["B"] == 8)
random.seed(0)
largos = [random.randint(10, 500) for _ in range(64)]   # tokens de cada respuesta
SLOTS = 8

# >>>
def estatico(largos):
    pasos = 0
    for i in range(0, len(largos), SLOTS):   # grupos de 8 fijos
        pasos += max(largos[i:i + SLOTS])     # esperan al más largo
    return pasos

def continuo(largos):
    cola, activos, pasos = list(largos), [], 0
    while cola or activos:
        while cola and len(activos) < SLOTS:  # slot libre: entra otro
            activos.append(cola.pop(0))
        activos = [r - 1 for r in activos if r > 1]   # un paso para todos
        pasos += 1
    return pasos

util = sum(largos)
for nombre, p in [("static", estatico(largos)), ("continuous", continuo(largos))]:
    print(f"{nombre:10s} {p} pasos {util / (p * SLOTS):.0%}"
          f" {util / (p * ms / 1000):.0f} tok/s")
# <<<
