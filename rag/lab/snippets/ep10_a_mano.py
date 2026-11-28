import sys, os, json, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
from _corpus import PREGUNTAS
from _etiquetas import RECHAZADAS, ACEPTADAS_DUDOSAS

AQUI = os.path.dirname(os.path.abspath(__file__))
R = {r["id"]: r for r in json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]}
P = {p["id"]: p for p in PREGUNTAS}
# >>>
print(f"las {len(RECHAZADAS)} rechazadas, leídas a mano:", dict(Counter(RECHAZADAS.values())))
for qid in ["q072", "q093"]:                    # dos equivocadas
    resp = R[qid]["rerank"]["respuesta"]
    print(textwrap.fill(f"{qid} {RECHAZADAS[qid]}: {resp}", 76))
print("de las 31 aceptadas, dudosas:", ACEPTADAS_DUDOSAS)
# <<<
