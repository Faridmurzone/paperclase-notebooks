import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from _datos import guardar_fig, mosaico
from _modelos_b import clasificador_digitos
from _ruido import Ruido
from _unet import cargar_modelo

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
red, _ = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_digitos.pt"), DEV)
R = Ruido(1000, "lineal")
juez = clasificador_digitos()      # regresión logística entrenada con los dígitos reales


@torch.no_grad()
def muestrear(sigma, n=48, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    x = torch.randn(n, 1, 8, 8, generator=g).to(DEV)
    for t in range(1000, 0, -1):
        eps = red(x, torch.full((n,), t, device=DEV))
        ab, b = R.alfa_barra[t], R.beta[t]
        x = (x - b / (1 - ab).sqrt() * eps) / R.alfa[t].sqrt()
        if t > 1:
            x = x + sigma(t) * torch.randn(x.shape, generator=g).to(DEV)
    return x.cpu()


# >>>
variantes = {"σ = √β_t": lambda t: R.beta[t].sqrt(),
             "σ = 0   ": lambda t: 0.0}
salen = {}
for nombre, sigma in variantes.items():
    x = muestrear(sigma)                            # 48 muestras, misma semilla
    clase = juez.predict(x.flatten(1).numpy())      # ¿qué dígito parece?
    salen[nombre] = x
    print(nombre, "clases:", torch.bincount(torch.tensor(clase), minlength=10).tolist())
    d = torch.cdist(x.flatten(1), x.flatten(1))
    print(f"   distancia media entre muestras {d.sum() / (48 * 47):.2f}")
# <<<
con, sin = salen["σ = √β_t"], salen["σ = 0   "]
guardar_fig("ep06_sin_ruido.json", {"con": mosaico([i[0].clamp(-1, 1) for i in con[:8]], por_fila=8, fondo=-1.6),
                                    "sin": mosaico([i[0].clamp(-1, 1) for i in sin[:8]], por_fila=8, fondo=-1.6)})
