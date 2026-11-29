import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

filas = B.leer("ep07_isoflop.json")   # corridas de lab/preparar_ep07.py

# >>>
C = 1e13
iso = [f for f in filas if f["C"] == C]
N = np.array([f["N"] for f in iso])
L = np.array([f["loss_val"] for f in iso])
k = L.argmin()
cerca = slice(max(0, k - 2), k + 3)       # 5 puntos alrededor del mínimo
u = np.log10(N[cerca])                    # u = log₁₀ N
c2, c1, c0 = np.polyfit(u, L[cerca], 2)   # L ≈ c₂u² + c₁u + c₀
u_opt = -c1 / (2 * c2)                    # donde la derivada es cero
print(f"c₂={c2:.3f}  c₁={c1:.3f}  c₀={c0:.3f}")
print(f"mejor medido: N={N[k]:,}  loss={L[k]:.3f}")
print(f"N óptimo = 10^{u_opt:.2f} = {10 ** u_opt:,.0f}")
print(f"loss en el óptimo = {np.polyval([c2, c1, c0], u_opt):.3f}")
# <<<
