import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import binomtest
from _corpus import PREGUNTAS
from _respuestas import acierta

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
P = {p["id"]: p for p in PREGUNTAS}
# >>>
def comparar(a, b):
    ga = [acierta(P[r["id"]], r[a]["respuesta"]) for r in R]
    gb = [acierta(P[r["id"]], r[b]["respuesta"]) for r in R]
    solo_a = sum(x and not y for x, y in zip(ga, gb))   # gana a
    solo_b = sum(y and not x for x, y in zip(ga, gb))   # gana b
    p = binomtest(solo_a, solo_a + solo_b, 0.5).pvalue  # ¿moneda justa?
    print(f"{a} vs {b}: gana {a} {solo_a}, gana {b} {solo_b}, p = {p:.3f}")

comparar("rerank", "bi")
comparar("oro", "rerank")
comparar("bi", "sin")
# <<<
