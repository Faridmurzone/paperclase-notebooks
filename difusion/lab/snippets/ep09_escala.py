import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import digitos
from _modelos_b import Autoencoder

d = torch.load(os.path.join(AQUI, "..", "datos", "ep09_ae.pt"))
ae = Autoencoder(c=d["c"])
ae.load_state_dict(d["estado"])
ae.eval()
X, _ = digitos()

# >>>
with torch.no_grad():
    media, logvar = ae.encode(X)              # los 1797 dígitos
var = logvar.exp()
kl = 0.5 * (media ** 2 + var - 1 - logvar).sum((1, 2, 3))   # contra N(0, I)
print(f"KL promedio por imagen: {kl.mean():.1f}  (pesa 1e-4 en la pérdida)")
print(f"σ del encoder: {var.sqrt().mean():.3f}")
desvio = media.std()                         # un solo número para todo
escala = 1 / desvio
print(f"desvío del latent {desvio:.3f} → escala {escala:.3f}")
z = media * escala                           # lo que ve la difusión
print(f"desvío después de escalar: {z.std():.3f}")
# <<<
