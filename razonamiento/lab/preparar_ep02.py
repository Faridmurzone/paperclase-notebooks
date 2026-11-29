"""ep02 y ep03: muestras con pedido "cot" sobre los primeros 100 problemas del set → datos/ep02_muestras.json.
Se genera de a 10 problemas y cada tramo se guarda en datos/ep02_parcial/ (se puede cortar y retomar).
Uso: python -I preparar_ep02.py [config ...]   (sin argumentos: todas, y al final arma ep02_muestras.json)
Si la GPU está ocupada: QWEN_DEVICE=cpu."""
import json
import os
import sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets")]
from _preparar_comun import AQUI, correr, guardar, problemas, prompt_chat  # noqa: E402
from _aritmetica import instruccion  # noqa: E402
P = problemas(100)
CFG = {"T1.0_p0.9": (1.0, 0.9, 16), "T0.7_p1.0": (0.7, 1.0, 8), "T0.3_p1.0": (0.3, 1.0, 8), "T1.0_p1.0": (1.0, 1.0, 4)}
DIR = os.path.join(AQUI, "datos", "ep02_parcial")
os.makedirs(DIR, exist_ok=True)
pedidas = sys.argv[1:] or list(CFG)
for nombre in pedidas:
    t, p, n = CFG[nombre]
    tramos = range(0, len(P), 10)
    for i in (reversed(tramos) if os.environ.get("AL_REVES") else tramos):   # AL_REVES=1: para correr dos procesos a la vez
        f = os.path.join(DIR, f"{nombre}_{i:03d}.json")
        if not os.path.exists(f):
            d = correr(f"{nombre} [{i}:{i + 10}]", P[i:i + 10], lambda tok, q: prompt_chat(tok, instruccion(q, "cot")), n, t, p,
                       semilla=1000 + i, lote=int(os.environ.get("LOTE", 160)))
            json.dump(d, open(f, "w"), ensure_ascii=False)
if not sys.argv[1:] or all(os.path.exists(os.path.join(DIR, f"{c}_{i:03d}.json")) for c in CFG for i in range(0, 100, 10)):
    out = {}
    for nombre in CFG:
        tramos = [json.load(open(os.path.join(DIR, f"{nombre}_{i:03d}.json"))) for i in range(0, 100, 10)]
        out[nombre] = tramos[0] | dict(filas=[fila for tr in tramos for fila in tr["filas"]], semilla="1000 + inicio del tramo")
    guardar("ep02_muestras.json", out)
