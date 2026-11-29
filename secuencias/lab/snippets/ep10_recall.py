import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
# >>>
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep10_medidas.json")))
print("CLAVE_SECRETA = 4821 | d tokens de código |")
print("assert CLAVE_SECRETA ==   → ¿4821?")
print(f"{'distancia':>9s} {'Mamba':>8s} {'Pythia':>8s}  (30 c/u)")
M = R["modelos"]["Mamba 130M"]["recall"]
P = R["modelos"]["Pythia 160M"]["recall"]
for m, p in zip(M, P):
    print(f"{m['distancia']:9d} {m['acierto']:8.0%} {p['acierto']:8.0%}")
# <<<
