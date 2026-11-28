import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import digitos
from _modelos_b import Autoencoder, clasificador_digitos

d = torch.load(os.path.join(AQUI, "..", "datos", "ep09_ae.pt"))
ae = Autoencoder(c=d["c"])
ae.load_state_dict(d["estado"])
ae.eval()
juez = clasificador_digitos()
X, _ = digitos()

# >>>
escala = d["escala"]
g = torch.Generator().manual_seed(0)
z = torch.randn(300, 1, 4, 4, generator=g)       # ¿y si el latent ya fuera
with torch.no_grad():                            # ruido normal?
    x = ae.decode(z / escala)
    z_real = ae.encode(X)[0] * escala
p = juez.predict_proba(x.flatten(1).numpy())
print(f"decodificar ruido N(0, I): juez seguro en {(p.max(1) > 0.9).mean():.0%}")
cov = torch.cov(z_real.flatten(1).T)
fuera = (cov - torch.diag(torch.diag(cov))).abs().mean()
print(f"latents reales: desvío {z_real.std():.2f}, "
      f"covarianza fuera de la diagonal {fuera:.2f}")
# <<<
