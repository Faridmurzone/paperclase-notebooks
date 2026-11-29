"""ep07: por qué en esta Mac no acelera. La fórmula de Leviathan et al. (Teorema 3.8) con el costo medido."""
import json
import os
import statistics as st

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep07.json")))
fs = [f for f in d["corridas"] if f["temp"] == 0 and f["gamma"] == 2]
alfa_medido = st.mean(f["alfa"] for f in fs)
# >>>
c = d["ms_draft"] / d["ms_target"]          # costo del draft / costo del target
print(f"draft {d['ms_draft']:.1f} ms, target {d['ms_target']:.1f} ms: c = {c:.2f}")
print(f"target: 1 token {d['ms_target_1']:.1f} ms, 5 tokens {d['ms_target_5']:.1f} ms")

def mejora(alfa, gamma, c):                  # Teorema 3.8
    return (1 - alfa ** (gamma + 1)) / ((1 - alfa) * (gamma * c + 1))

alfa = round(alfa_medido, 2)
print(f"alfa medido = {alfa}")
for gamma in (2, 4):
    print(f"gamma {gamma}: c={c:.2f} -> x{mejora(alfa, gamma, c):.2f}"
          f"   c=0.05 -> x{mejora(alfa, gamma, 0.05):.2f}")
# <<<
