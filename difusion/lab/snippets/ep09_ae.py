import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import digitos, guardar_fig, mosaico
from _modelos_b import Autoencoder, clasificador_digitos

d = torch.load(os.path.join(AQUI, "..", "datos", "ep09_ae.pt"))
ae = Autoencoder(c=d["c"])
ae.load_state_dict(d["estado"])
ae.eval()
juez = clasificador_digitos()

# >>>
X, y = digitos()                                 # 1797 dígitos (1, 8, 8)
with torch.no_grad():
    media, logvar = ae.encode(X)                 # encoder → latent
    rec = ae.decode(media)                       # decoder ← latent
print("imagen:", tuple(X.shape[1:]), "=", X[0].numel(), "números")
print("latent:", tuple(media.shape[1:]), "=", media[0].numel(), "números")
print(f"error de reconstrucción (MSE): {((rec - X) ** 2).mean():.4f}")
acierto = (juez.predict(rec.flatten(1).numpy()) == y.numpy()).mean()
print(f"el juez reconoce la reconstrucción: {acierto:.1%}")
# <<<
idx = [0, 1, 2, 3, 4, 5, 6, 7]
lat = media[idx, 0]
lat_up = [l.repeat_interleave(2, 0).repeat_interleave(2, 1) for l in lat]   # 4×4 → 8×8 para el dibujo
lat_up = [(l - l.min()) / (l.max() - l.min()) * 2 - 1 for l in lat_up]
guardar_fig("ep09_ae.json", {"m": mosaico([X[i, 0] for i in idx] + lat_up + [rec[i, 0].clamp(-1, 1) for i in idx], por_fila=8, fondo=-1.6),
                             "lat0": [[round(float(v), 2) for v in fila] for fila in media[0, 0]]})
