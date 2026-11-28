import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
from _corpus import PREGUNTAS
from _respuestas import acierta
from _generador import dice_no_se

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
P = {p["id"]: p for p in PREGUNTAS}
# >>>
def clasificar(r, cond="rerank"):
    c = r[cond]
    if r["oro"]["docs"][0] not in c["docs"]:
        return "1 no lo trajo"                  # falla la búsqueda
    if dice_no_se(c["respuesta"]):
        return "2 estaba y dijo no sé"          # no usó el contexto
    if not acierta(P[r["id"]], c["respuesta"]):
        return "3 estaba y respondió mal"
    return "4 correcta"

for k, n in sorted(Counter(clasificar(r) for r in R).items()):
    print(f"{k:26} {n:3}")
fuera = [r for r in R if clasificar(r) == "1 no lo trajo"]
print("sin el documento: dijo no sé",
      sum(dice_no_se(r["rerank"]["respuesta"]) for r in fuera), "de", len(fuera))
# <<<
