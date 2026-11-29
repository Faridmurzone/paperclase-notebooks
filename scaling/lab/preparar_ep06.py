"""ep06: una sola corrida extra para mostrar qué esconde la envolvente.

El barrido principal entrena cada tamaño con UN coseno de 40 M de bytes: el punto de su curva en 10 M de bytes es un
modelo a mitad del coseno (learning rate todavía alto). Acá se entrenan dos tamaños del barrido (N ≈ 85 mil y ≈ 312 mil),
mismo learning rate y misma semilla, con su propio coseno de 10 M de bytes, y se compara la loss en el mismo punto.

    lab/datos/ep06_coseno.json → [{N, tokens, loss_corto (coseno propio), loss_largo (curva del barrido en ese punto)}]

Uso: cd lab && .venv/bin/python -I preparar_ep06.py"""
import math
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import numpy as np  # noqa: E402

import _escala as E  # noqa: E402
import _escala_b as B  # noqa: E402

res = []
for forma in [(3, 48), (4, 80)]:
    largo = next(c for c in E.BARRIDO if (c["n_layer"], c["d_model"]) == forma)
    corto = dict(largo, tokens=10_000_000)
    r_corto = E.entrenar(corto, verbose=False)
    r_largo = E.corrida(largo)
    pts = [(p["tokens"], p["loss_val"]) for p in r_largo["curva"] if p["tokens"] > 0]
    t, l = np.log(np.array(pts)).T
    D = r_corto["pasos"] * r_corto["tokens_por_paso"]
    res.append(dict(N=r_corto["N"], tokens=D, lr=corto["lr"], loss_corto=r_corto["loss_val"],
                    loss_largo=float(math.exp(np.interp(math.log(D), t, l))),
                    curva_corto=[(p["tokens"], p["loss_val"]) for p in r_corto["curva"]],
                    curva_largo=pts))
    print({k: v for k, v in res[-1].items() if not k.startswith("curva")})
B.guardar("ep06_coseno.json", res)
