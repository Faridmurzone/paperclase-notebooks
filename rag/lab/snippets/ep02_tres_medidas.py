"""ep02 — producto punto, coseno y distancia con vectores de 2 números."""
import numpy as np

# >>>
a = np.array([3.0, 1.0])
b = np.array([1.0, 1.0])
c = 2.5 * b                       # misma dirección que b, más largo


def coseno(x, y):
    return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))


for nombre, v in [("b", b), ("c", c)]:
    print(f"a·{nombre} = {a @ v:5.2f}   cos = {coseno(a, v):.3f}"
          f"   dist = {np.linalg.norm(a - v):.2f}")
print("ángulo entre a y b:", round(np.degrees(np.arccos(coseno(a, b))), 1))
# <<<
