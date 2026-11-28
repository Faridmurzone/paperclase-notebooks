"""Ablaciones de ep05: la misma UNetChica entrenada tres veces, igual en todo (pasos, semilla, datos) salvo una pieza.

    abl_base.pt     UNetChica()                    skip connections y time embedding
    abl_sinskip.pt  UNetChica(skips=False)         concatena ceros en lugar de la skip (mismos parámetros)
    abl_sint.pt     UNetChica(usar_t=False)        el time embedding se reemplaza por ceros

Entrena con los primeros 1.500 dígitos; los 297 restantes quedan para evaluar (lo hace el snippet ep05_ablacion).
Uso: cd lab && .venv/bin/python -I preparar_ep05.py"""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "snippets"))
from preparar_ep04 import entrenar  # noqa: E402

from _datos import digitos, ruta_lab  # noqa: E402
from _unet import UNetChica, contar, guardar_modelo  # noqa: E402

PASOS = 8000
X, _ = digitos()
Xtr = X[:1500]
for nombre, kw in [("base", {}), ("sinskip", dict(skips=False)), ("sint", dict(usar_t=False))]:
    m, hist, seg = entrenar(UNetChica(**kw), Xtr, pasos=PASOS, batch=128, lr=2e-4, semilla=7, nombre=nombre)
    guardar_modelo(m, ruta_lab("datos", f"abl_{nombre}.pt"), T=1000, schedule="lineal", pasos=PASOS, batch=128,
                   lr=2e-4, ema=0.999, train=1500, historia=hist, segundos=round(seg), parametros=contar(m))
