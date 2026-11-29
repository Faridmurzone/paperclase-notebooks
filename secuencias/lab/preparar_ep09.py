"""ep09 — associative recall (estilo MQAR) con 8 y 16 pares: atención softmax, linear attention, S4D y Mamba, d = 64 y
2 capas en los cuatro (parámetros del mismo orden), mismos pasos y learning rate. Después, Mamba con 16 pares achicando el
estado (n_estado 16 → 4 → 2 → 1) con los demás tamaños fijos. Vocabulario fijo (64 claves, 64 valores).
Atención en CPU (su máscara se arma en CPU); SSMs en la GPU de la Mac. Guarda lab/datos/ep09_recall.json.
Uso: .venv/bin/python -I preparar_ep09.py   (~13 min)"""
import functools
import json
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch  # noqa: E402

from _ssm import S4D, Mamba  # noqa: E402
from _tareas import Lote, ModeloSecuencia, contar_parametros, crear_modelo, entrenar, tarea_recall  # noqa: E402

GPU = "mps" if torch.backends.mps.is_available() else "cpu"
PASOS, LR, D, Q = 4000, 2e-3, 64, 8
VOCAB = 1 + 64 + 64
SALIDA = os.path.join(AQUI, "datos", "ep09_recall.json")


def generador(P, dev):
    base = functools.partial(tarea_recall, n_pares=P, n_consultas=Q, n_claves=64, n_valores=64)
    if dev == "cpu":
        return base

    def g(n, seed):
        l = base(n, seed=seed)
        return Lote(l.x.to(dev), l.y.to(dev), l.mascara.to(dev), l.vocab)
    return g


def modelo(tipo, P, n_estado=16):
    T = 2 * P + Q
    if tipo in ("softmax", "lineal"):
        return crear_modelo(tipo, VOCAB, d=D, capas=2, max_len=T), "cpu"
    torch.manual_seed(0)
    if tipo == "s4d":
        return ModeloSecuencia(VOCAB, D, 2, lambda d: S4D(d, n_estado=16)), GPU
    return ModeloSecuencia(VOCAB, D, 2, lambda d: Mamba(d, n_estado=n_estado)), GPU


def baseline(P, n=4096):
    """Acierto de quien responde un valor al azar de los que aparecieron en la secuencia (sabe el formato, no la clave)."""
    l = tarea_recall(n, n_pares=P, n_consultas=Q, n_claves=64, n_valores=64, seed=777)
    g = torch.Generator().manual_seed(0)
    vals = l.x[:, 1:2 * P:2]
    elegido = vals[torch.arange(n)[:, None], torch.randint(0, P, (n, Q), generator=g)]
    return (elegido == l.y[:, 2 * P:]).float().mean().item()


def correr(tipo, P, n_estado=16):
    m, dev = modelo(tipo, P, n_estado)
    m = m.to(dev)
    t0 = time.time()
    hist = entrenar(m, generador(P, dev), pasos=PASOS, lr=LR, cada=500)
    r = dict(tipo=tipo, pares=P, n_estado=n_estado, parametros=contar_parametros(m), device=dev,
             segundos=round(time.time() - t0), acc_token=hist[-1]["acc_token"], historia=hist)
    print(tipo, P, n_estado, r["parametros"], f"{r['segundos']}s", round(r["acc_token"], 3), flush=True)
    return r


if __name__ == "__main__":
    out = dict(pasos=PASOS, lr=LR, d=D, consultas=Q, vocab=VOCAB, baseline={}, corridas=[])
    for P in (8, 16):
        out["baseline"][P] = round(baseline(P), 4)
    print("baseline", out["baseline"], flush=True)
    for P in (8, 16):
        for tipo in ("softmax", "lineal", "s4d", "mamba"):
            out["corridas"].append(correr(tipo, P))
            json.dump(out, open(SALIDA, "w"), indent=1)
    for N in (4, 2, 1):
        out["corridas"].append(correr("mamba", 16, n_estado=N))
        json.dump(out, open(SALIDA, "w"), indent=1)
    print("listo", flush=True)
