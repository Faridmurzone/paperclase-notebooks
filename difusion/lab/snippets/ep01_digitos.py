import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _datos import a_digito, digitos, guardar_fig, mosaico

# >>>
X, y = digitos()                  # sklearn load_digits, en [-1, 1]
print("forma:", tuple(X.shape), "· etiquetas:", y[:10].tolist())
print(f"rango: {X.min():.0f} a {X.max():.0f}")
x = X[0, 0]                       # un «0», 8 × 8
for fila in a_digito(x)[1:5]:     # 4 filas, de vuelta en 0..16
    print(" ".join(f"{v:2.0f}" for v in fila.tolist()))
print("números por imagen:", x.numel())
# <<<
guardar_fig("ep01_digitos.json", {"m": mosaico([X[i, 0] for i in range(10)], por_fila=5)})
