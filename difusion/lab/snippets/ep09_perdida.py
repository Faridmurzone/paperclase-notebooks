import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import digitos
from _modelos_b import Autoencoder
from _ruido import Ruido
from _unet import cargar_modelo

DATOS = os.path.join(AQUI, "..", "datos")
d = torch.load(os.path.join(DATOS, "ep09_ae.pt"))
ae = Autoencoder(c=d["c"])
ae.load_state_dict(d["estado"])
ae.eval()
red, meta = cargar_modelo(os.path.join(DATOS, "ep09_unet_latente.pt"))
red_pix, _ = cargar_modelo(os.path.join(DATOS, "ddpm_digitos.pt"))
R = Ruido(1000, "lineal")
X, _ = digitos()
g = torch.Generator().manual_seed(0)

# >>>
with torch.no_grad():
    z0 = ae.encode(X)[0] * meta["escala"]      # los datos ahora son latents
    t = torch.randint(1, 1001, (len(z0),), generator=g)
    eps = torch.randn(z0.shape, generator=g)
    zt, _ = R.q_sample(z0, t, eps)             # mismo forward process
    loss = ((red(zt, t) - eps) ** 2).mean()    # misma pérdida de DDPM
    e_pix = torch.randn(X.shape, generator=g)
    xt, _ = R.q_sample(X, t, e_pix)            # lo mismo, en píxeles
    loss_pix = ((red_pix(xt, t) - e_pix) ** 2).mean()
print("z0:", tuple(z0.shape), "· desvío", round(z0.std().item(), 3))
print(f"pérdida en el latent: {loss:.4f}")
print(f"pérdida en píxeles:  {loss_pix:.4f}")
print("misma UNetChica:", meta["parametros"], "parámetros")
# <<<
