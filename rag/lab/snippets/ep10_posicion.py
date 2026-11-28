import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import binomtest
from _corpus import PREGUNTAS
from _respuestas import acierta
from _generador import dice_no_se

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep10_posicion.json")))["preguntas"]
P = {p["id"]: p for p in PREGUNTAS}
# >>>
# el correcto + 4 distractores; el correcto en la posición 1, 3 o 5
ok = {pos: [acierta(P[r["id"]], r[f"pos{pos}"]) for r in R] for pos in (1, 3, 5)}
for pos in (1, 3, 5):
    nose = np.mean([dice_no_se(r[f"pos{pos}"]) for r in R])
    print(f"correcto en {pos}º de 5: acierta {np.mean(ok[pos]):.0%}, "
          f"dice no sé {nose:.0%}")
a = sum(x and not y for x, y in zip(ok[5], ok[1]))     # gana el 5º
b = sum(y and not x for x, y in zip(ok[5], ok[1]))     # gana el 1º
print(f"5º vs 1º: {a} a {b}, p = {binomtest(a, a + b, 0.5).pvalue:.4f}")
# <<<
