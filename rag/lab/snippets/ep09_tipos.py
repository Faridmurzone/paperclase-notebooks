import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _respuestas import acierta
from _generador import dice_no_se

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
P = {p["id"]: p for p in PREGUNTAS}
# >>>
print("tipo          sin   rerank   oro   «No sé» con rerank")
for tipo in ["codigo", "parafrasis", "largo"]:
    F = [r for r in R if r["tipo"] == tipo]
    a = {c: np.mean([acierta(P[r["id"]], r[c]["respuesta"]) for r in F])
         for c in ["sin", "rerank", "oro"]}
    nose = np.mean([dice_no_se(r["rerank"]["respuesta"]) for r in F])
    print(f"{tipo:11} {a['sin']:5.0%} {a['rerank']:7.0%} {a['oro']:5.0%}"
          f"   {nose:5.0%}")
# <<<
