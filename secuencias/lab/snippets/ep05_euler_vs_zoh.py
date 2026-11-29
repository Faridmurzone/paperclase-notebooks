"""ep05: con entrada constante en cada paso, ZOH es exacto; Euler se equivoca más cuanto más grande es Δ."""
import math

a, b = -1.0, 1.0
xs = [1.0] * 5 + [0.0] * 5                 # un escalón de 5 pasos y después nada

def exacto(delta, sub=10_000):             # integra la ecuación con pasos diminutos
    h, out = 0.0, []
    for x in xs:
        for _ in range(sub):
            h += (delta / sub) * (a * h + b * x)
        out.append(h)
    return out
# >>>
def recurrencia(a_bar, b_bar):
    h, out = 0.0, []
    for x in xs:
        h = a_bar * h + b_bar * x          # hₖ = Ā hₖ₋₁ + B̄ xₖ
        out.append(h)
    return out

for delta in [0.1, 0.5]:
    ref = exacto(delta)
    zoh = recurrencia(math.exp(delta * a), (math.exp(delta * a) - 1) / a * b)
    eul = recurrencia(1 + delta * a, delta * b)
    err = lambda hs: max(abs(p - q) for p, q in zip(hs, ref))
    print(f"Δ = {delta}:  error máx. ZOH {err(zoh):.1e}  Euler {err(eul):.1e}")
# <<<
