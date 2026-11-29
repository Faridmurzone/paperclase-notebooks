import json, os, sys
import numpy as np
from collections import Counter
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import extraer_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep02_muestras.json")))
greedy = json.load(open(os.path.join(AQUI, "..", "datos", "ep01_greedy.json")))["cot"]["filas"][:100]
def votar(respuestas):
    validas = [a for a in respuestas if a is not None]
    return Counter(validas).most_common(1)[0][0] if validas else None
rng = np.random.default_rng(0)
curvas = {}
# >>>
def maj_at_k(fila, k, sorteos=200):   # votar entre k cadenas elegidas al azar
    resp = [extraer_respuesta(m["texto"], estricto=False)
            for m in fila["muestras"]]
    n = len(resp)
    veces = 1 if k == n else sorteos
    gana = [votar([resp[i] for i in rng.choice(n, k, replace=False)])
            == fila["respuesta"] for _ in range(veces)]
    return np.mean(gana)

ok = np.mean([extraer_respuesta(f["muestras"][0]["texto"], estricto=False)
              == f["respuesta"] for f in greedy])
print(f"greedy (una cadena): {ok:.2f}")
print("           k=1  k=2  k=4  k=8 k=16")
for cfg in ["T0.7_p1.0", "T1.0_p0.9"]:
    filas = datos[cfg]["filas"]
    ks = [k for k in [1, 2, 4, 8, 16] if k <= len(filas[0]["muestras"])]
    fila_k = [np.mean([maj_at_k(f, k) for f in filas]) for k in ks]
    curvas[cfg] = [[k, round(float(x), 4)] for k, x in zip(ks, fila_k)]
    nombre = "T=0.7" if cfg == "T0.7_p1.0" else "T=1 p=.9"
    print(f"{nombre:9s}" + "".join(f"{x:5.2f}" for x in fila_k))
# <<<
json.dump(dict(greedy=float(ok), maj=curvas), open(os.path.join(AQUI, "..", "datos", "ep03_maj_at_k.json"), "w"))
