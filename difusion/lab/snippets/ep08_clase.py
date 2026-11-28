import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ruido import Ruido
from _unet import cargar_modelo

red, meta = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_digitos_clase.pt"))
R = Ruido(1000, "lineal")
g = torch.Generator().manual_seed(0)

# >>>
print("clases:", red.n_clases, "+ la vacía (índice 10)")
print("p de entrenar sin clase:", meta["p_vacia"])
x0 = torch.zeros(64, 1, 8, 8)                    # mismo x_t para comparar
with torch.no_grad():
    for t in (900, 500, 100, 10):
        tt = torch.full((64,), t)
        xt, _ = R.q_sample(x0, tt, torch.randn(x0.shape, generator=g))
        e_c = red(xt, tt, torch.full((64,), 3))  # «quiero un 3»
        e_u = red(xt, tt)                        # sin clase (y = ∅)
        rel = (e_c - e_u).norm() / e_u.norm()
        print(f"t={t:3d}: ‖ε̂(x,3) − ε̂(x,∅)‖ / ‖ε̂(x,∅)‖ = {rel:.3f}")
# <<<
