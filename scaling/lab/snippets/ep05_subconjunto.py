import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E
import _cfg_ep04_05 as K

indice = [i for i in json.load(open(f"{E.DATOS}/indice.json")) if not i["val"]]
# >>>
def primeros(archivos, U):                 # los archivos que entran en los primeros U bytes
    total, sal = 0, []
    for a in archivos:
        sal.append(a["ruta"])
        total += a["largo"]
        if total >= U:
            return sal

orden = np.random.default_rng(0).permutation(len(indice))   # = E.train_mezclado()
cfg = K.cfg_repetidos(600_000)             # 600 mil bytes únicos, 16 epochs
for nombre, archivos, r in [
        ("alfabético", indice, E.corrida(cfg)),
        ("al azar", [indice[k] for k in orden], E.corrida_mezclada(cfg))]:
    fs = primeros(archivos, 600_000)
    mejor = min(p["loss_val"] for p in r["curva"])
    print(f"{nombre}: {len(fs)} archivos, val {mejor:.3f} nats")
    print("   ", ", ".join(f.split("/")[-1] for f in fs[:3]), "...", fs[-1].split("/")[-1])
# <<<
