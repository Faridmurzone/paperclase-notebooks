import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala as E
import _escala_b as B

corridas = E.barrido()
C = np.geomspace(1e12, 1.2e15, 600)
mejor, quien = np.full(len(C), np.inf), np.full(len(C), -1)
for i, r in enumerate(corridas):
    f = np.log([p["flops"] for p in r["curva"][1:]])
    l = np.array([p["loss_val"] for p in r["curva"][1:]])
    L_i = np.interp(np.log(C), f, l, left=np.inf, right=np.inf)
    gana = L_i < mejor
    mejor[gana], quien[gana] = L_i[gana], i

# >>>
# envolvente armada solo con modelos que todavía entrenan (sin tramos planos)
x, y = C[np.isfinite(mejor)], mejor[np.isfinite(mejor)]
a, alfa = B.ajustar_potencia(x, y)              # L = a·C^(−α)
E_, A, alfa_E = B.ajustar_potencia_E(x, y)      # L = E + A·C^(−α)
print(f"sin piso:  L = {a:.2f} · C^(−{alfa:.3f})")
print(f"con piso:  L = {E_:.2f} + {A:.0f} · C^(−{alfa_E:.3f})")
for c in [1e15, 1e16, 1e17]:
    print(f"C={c:.0e}: sin piso {a * c ** -alfa:.3f}"
          f"  con piso {E_ + A * c ** -alfa_E:.3f}")
# <<<
