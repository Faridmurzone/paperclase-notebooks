import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ruido import Ruido

# >>>
R = Ruido(1000, "lineal")
print(" t   ᾱ_t     1/√α_t  coef. de ε̂  σ_t=√β_t")
for t in (1000, 500, 100, 1):
    ab, a, b = R.alfa_barra[t], R.alfa[t], R.beta[t]
    coef_eps = b / (1 - ab).sqrt() / a.sqrt()   # lo que se resta de ε̂
    print(f"{t:4d}  {ab:.4f}  {1 / a.sqrt():.4f}  {coef_eps:.4f}"
          f"      {b.sqrt():.4f}")
# <<<
