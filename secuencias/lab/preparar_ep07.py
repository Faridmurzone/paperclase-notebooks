"""ep07 — selective copying: S4D (LTI) contra el mismo bloque Mamba sin selección (LTI) y Mamba selectivo.
Mismo tamaño de estado por capa (1024 números) y parámetros del mismo orden. Guarda lab/datos/ep07_copia_selectiva.json.
Uso: .venv/bin/python -I preparar_ep07.py   (~8 min en la GPU de la Mac)"""
import functools
import json
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch  # noqa: E402

from _ssm import S4D, Mamba  # noqa: E402
from _tareas import Lote, ModeloSecuencia, contar_parametros, entrenar, tarea_copia_selectiva  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
CONF = dict(n_datos=8, largo=64, n_simbolos=8)
PASOS = int(os.environ.get("PASOS", 2000))


def en_device(generar):
    def g(n, seed):
        l = generar(n, seed=seed)
        return Lote(l.x.to(DEV), l.y.to(DEV), l.mascara.to(DEV), l.vocab)
    return g


# S4D entrena 4× más pasos (8000): es rápido (FFT) y así se ve si con más presupuesto alcanza al selectivo.
PASOS_MODELO = {"S4D": 4 * PASOS}
MODELOS = {
    # nombre: (d del modelo, mezclador). Estado por capa: S4D 64 canales × 16 = 1024; Mamba 2·32 canales × 16 = 1024.
    "S4D": (64, lambda d: S4D(d, n_estado=16)),
    "Mamba sin selección": (32, lambda d: Mamba(d, n_estado=16, selectivo=False)),
    "Mamba selectivo": (32, lambda d: Mamba(d, n_estado=16, selectivo=True)),
}

if __name__ == "__main__":
    gen = en_device(functools.partial(tarea_copia_selectiva, **CONF))
    salida = dict(conf=CONF, pasos=PASOS, device=DEV, modelos={})
    for nombre, (d, mezclador) in MODELOS.items():
        torch.manual_seed(0)
        modelo = ModeloSecuencia(CONF["n_simbolos"] + 2, d, 2, mezclador).to(DEV)
        t0 = time.time()
        hist = entrenar(modelo, gen, pasos=PASOS_MODELO.get(nombre, PASOS), batch=64, lr=3e-3, cada=250)
        salida["modelos"][nombre] = dict(d=d, parametros=contar_parametros(modelo), estado_por_capa=1024,
                                         segundos=round(time.time() - t0, 1), historia=hist)
        print(nombre, contar_parametros(modelo), f"{time.time() - t0:.0f}s", hist[-1], flush=True)
        if nombre == "Mamba selectivo":
            torch.save(modelo.cpu().state_dict(), os.path.join(AQUI, "datos", "ep07_mamba_selectivo.pt"))
        json.dump(salida, open(os.path.join(AQUI, "datos", "ep07_copia_selectiva.json"), "w"), indent=1)
