"""Entrena (una vez) lo de ep09, difusión latente:
    ep09_ae.pt            Autoencoder (_modelos_b): dígito 8×8 → latent 4×4×1 (f = 2) → dígito, con KL chica
    ep09_unet_latente.pt  la MISMA UNetChica y la MISMA receta que ddpm_digitos.pt (preparar_ep04.entrenar),
                          pero sobre los latents reescalados a desvío 1 (como Latent Diffusion, apéndice)
Uso: cd lab && .venv/bin/python -I preparar_ep09.py   (~5 min)"""
import os
import sys
import time

import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "snippets"))
from _modelos_b import DATOS, Autoencoder  # noqa: E402
from _datos import digitos  # noqa: E402
from _unet import UNetChica, contar, guardar_modelo  # noqa: E402
from preparar_ep04 import entrenar  # noqa: E402

torch.manual_seed(0)
X, y = digitos()
t0 = time.time()
RUTA_AE = os.path.join(DATOS, "ep09_ae.pt")

# 1) autoencoder con KL chica (Latent Diffusion usa ~1e-6 con autoencoders grandes; acá, 1e-4)
ae = Autoencoder(c=1)
opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
ITER = 6000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITER)
for it in range(ITER):
    x = X[torch.randint(0, len(X), (128,))]
    media, logvar = ae.encode(x)
    z = media + (0.5 * logvar).exp() * torch.randn_like(media)
    rec = ((ae.decode(z) - x) ** 2).mean()
    kl = 0.5 * (media ** 2 + logvar.exp() - 1 - logvar).sum((1, 2, 3)).mean()
    loss = rec + 1e-4 * kl
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 1000 == 0 or it == ITER - 1:
        print(f"  ae it {it:5d} rec {rec.item():.4f} kl {kl.item():.1f}", flush=True)
ae.eval()
with torch.no_grad():
    Z = ae.encode(X)[0]
escala = (1 / Z.std()).item()
print(f"desvío del latent {Z.std().item():.3f} → escala {escala:.3f}")
torch.save({"estado": ae.state_dict(), "c": 1, "escala": escala}, RUTA_AE)

# 2) difusión en el latent: misma red, misma receta que el DDPM de píxeles
m, hist, seg = entrenar(UNetChica(canales=1), Z * escala, pasos=20000, batch=128, lr=2e-4, nombre="latente")
guardar_modelo(m, os.path.join(DATOS, "ep09_unet_latente.pt"), T=1000, schedule="lineal", pasos=20000, batch=128,
               lr=2e-4, ema=0.999, historia=hist, segundos=round(seg), parametros=contar(m), escala=escala)
print(f"listo en {time.time() - t0:.0f}s")
