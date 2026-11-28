"""Entrena UNA vez los modelos DDPM de la serie y los guarda en lab/datos/ (los snippets solo cargan y evalúan).

    ddpm_2d.pt              MLP2D sobre el swiss roll 2D, schedule lineal T = 1000
    ddpm_digitos.pt         UNetChica sobre load_digits 8×8 en [-1, 1], schedule lineal T = 1000 (pesos EMA)
    ddpm_digitos_clase.pt   igual, condicionada por clase (n_clases=10) con la clase vacía (índice 10) el 10 % de las
                            veces: sirve para classifier-free guidance (ep08)

meta de cada archivo: T, schedule, pasos, batch, lr, ema, historia (pérdida media cada 200 pasos), segundos.
Uso: cd lab && .venv/bin/python -I preparar_ep04.py [2d|digitos|clase ...]   (sin argumentos: los tres)"""
import copy
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch  # noqa: E402

from _datos import digitos, dispositivo, rollo2d, ruta_lab  # noqa: E402
from _ruido import Ruido  # noqa: E402
from _unet import MLP2D, UNetChica, contar, guardar_modelo  # noqa: E402

DEV = dispositivo()
R = Ruido(1000, "lineal")


def entrenar(modelo, X, pasos, batch, lr, ema=0.999, y=None, p_vacia=0.0, semilla=0, nombre=""):
    torch.manual_seed(semilla)
    modelo = modelo.to(DEV).train()
    media = copy.deepcopy(modelo).eval()
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    Xd = X.to(DEV)
    yd = y.to(DEV) if y is not None else None
    hist, acc, t0 = [], 0.0, time.time()
    for k in range(1, pasos + 1):
        idx = torch.randint(0, len(Xd), (batch,), device=DEV)
        x0 = Xd[idx]
        t = R.sortear_t(batch).to(DEV)
        xt, eps = R.q_sample(x0, t)
        if yd is not None:
            yy = yd[idx].clone()
            yy[torch.rand(batch, device=DEV) < p_vacia] = modelo.n_clases
            pred = modelo(xt, t, yy)
        else:
            pred = modelo(xt, t)
        loss = ((pred - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pm, pe in zip(modelo.parameters(), media.parameters()):
                pe.mul_(ema).add_(pm.detach(), alpha=1 - ema)
        acc += loss.item()
        if k % 200 == 0:
            hist.append([k, round(acc / 200, 5)])
            acc = 0.0
            if k % 2000 == 0:
                print(f"{nombre} paso {k}: pérdida {hist[-1][1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    # los buffers (no hay BatchNorm) no cambian; la EMA ya está en `media`
    return media.cpu(), hist, time.time() - t0


def main(que):
    os.makedirs(ruta_lab("datos"), exist_ok=True)
    if "2d" in que:
        X = rollo2d(20000, semilla=0)
        m, hist, seg = entrenar(MLP2D(), X, pasos=20000, batch=512, lr=1e-3, ema=0.999, nombre="2d")
        guardar_modelo(m, ruta_lab("datos", "ddpm_2d.pt"), T=R.T, schedule="lineal", pasos=20000, batch=512, lr=1e-3,
                       ema=0.999, historia=hist, segundos=round(seg), parametros=contar(m))
    if "digitos" in que:
        X, _ = digitos()
        m, hist, seg = entrenar(UNetChica(), X, pasos=20000, batch=128, lr=2e-4, nombre="digitos")
        guardar_modelo(m, ruta_lab("datos", "ddpm_digitos.pt"), T=R.T, schedule="lineal", pasos=20000, batch=128, lr=2e-4,
                       ema=0.999, historia=hist, segundos=round(seg), parametros=contar(m))
    if "clase" in que:
        X, y = digitos()
        m, hist, seg = entrenar(UNetChica(n_clases=10), X, pasos=20000, batch=128, lr=2e-4, y=y, p_vacia=0.1,
                                semilla=1, nombre="clase")
        guardar_modelo(m, ruta_lab("datos", "ddpm_digitos_clase.pt"), T=R.T, schedule="lineal", pasos=20000, batch=128,
                       lr=2e-4, ema=0.999, p_vacia=0.1, historia=hist, segundos=round(seg), parametros=contar(m))


if __name__ == "__main__":
    main(sys.argv[1:] or ["2d", "digitos", "clase"])
