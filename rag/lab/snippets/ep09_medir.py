import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _respuestas import acierta, variantes

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
P = {p["id"]: p for p in PREGUNTAS}
# >>>
p = P["q015"]                                   # la del adicional para la bici
print(variantes(p))                             # qué cuenta como correcto
print(acierta(p, "un adicional de $20 por mes"),
      acierta(p, "No, no reciben dinero."))

for cond in ["sin", "bi", "rerank", "oro"]:     # precalculadas: 101 × 4
    ok = [acierta(P[r["id"]], r[cond]["respuesta"]) for r in R]
    print(f"{cond:7} acierta {np.mean(ok):5.0%}  ({sum(ok)} de {len(ok)})")
# <<<
