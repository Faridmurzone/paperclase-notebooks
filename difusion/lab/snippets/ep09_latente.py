import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from torch.utils.flop_counter import FlopCounterMode
from _datos import guardar_fig, mosaico
from _modelos_b import Autoencoder, clasificador_digitos
from _muestreo_b import DEV, ddim
from _ruido import Ruido
from _unet import cargar_modelo

DATOS = os.path.join(AQUI, "..", "datos")
d = torch.load(os.path.join(DATOS, "ep09_ae.pt"))
ae = Autoencoder(c=d["c"])
ae.load_state_dict(d["estado"])
ae.eval()
red_lat, meta = cargar_modelo(os.path.join(DATOS, "ep09_unet_latente.pt"), DEV)
red_pix, _ = cargar_modelo(os.path.join(DATOS, "ddpm_digitos.pt"), DEV)
R = Ruido(1000, "lineal")
juez = clasificador_digitos()


def flops(f, *a):
    with FlopCounterMode(display=False) as fc:
        f(*a)
    return fc.get_total_flops()


# >>>
escala = meta["escala"]
g = torch.Generator().manual_seed(0)
z = ddim(red_lat, R, torch.randn(300, 1, 4, 4, generator=g).to(DEV), pasos=50)
with torch.no_grad():
    x_lat = ae.decode(z / escala)                # volver a píxeles
x_pix = ddim(red_pix, R, torch.randn(300, 1, 8, 8, generator=g).to(DEV), pasos=50)
for nombre, x in (("latente", x_lat), ("píxeles", x_pix)):
    p = juez.predict_proba(x.flatten(1).numpy())
    print(f"{nombre}: el juez está seguro en {(p.max(1) > 0.9).mean():.0%}")
red_lat, red_pix = red_lat.cpu(), red_pix.cpu()
t = torch.tensor([500])
f_lat = flops(red_lat, torch.zeros(1, 1, 4, 4), t)
f_pix = flops(red_pix, torch.zeros(1, 1, 8, 8), t)
f_dec = flops(ae.decode, torch.zeros(1, 1, 4, 4))
print(f"FLOPs por pasada: latente {f_lat / 1e6:.1f} M · "
      f"píxeles {f_pix / 1e6:.1f} M")
print(f"decoder, una vez al final: {f_dec / 1e6:.2f} M")
print(f"50 pasos: {50 * f_lat / 1e6 + f_dec / 1e6:.0f} M contra {50 * f_pix / 1e6:.0f} M")
# <<<
guardar_fig("ep09_latente.json", {"m": mosaico([x_lat[i, 0].clamp(-1, 1) for i in range(10)] + [x_pix[i, 0].clamp(-1, 1) for i in range(10)], por_fila=10, fondo=-1.6)})
