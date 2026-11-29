import json, os, sys
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import extraer_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep02_muestras.json")))
# 16 o 32 muestras por problema según la temperature, 100 problemas (lab/preparar_ep02.py)
# >>>
def pass_at_k(n, c, k):              # Chen et al. 2021: estimador sin sesgo
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

def correctas(fila):                 # c: cuántas de las n acertaron
    return sum(extraer_respuesta(m["texto"], estricto=False)
               == fila["respuesta"] for m in fila["muestras"])

print("           k=1  k=2  k=4  k=8 k=16")
for cfg in ["T0.3_p1.0", "T0.7_p1.0", "T1.0_p0.9"]:
    filas = datos[cfg]["filas"]
    n = len(filas[0]["muestras"])                 # 8 o 16
    fila_k = [np.mean([pass_at_k(n, correctas(f), k) for f in filas])
              for k in [1, 2, 4, 8, 16] if k <= n]   # k nunca mayor que n
    nombre = {"T0.3_p1.0": "T=0.3", "T0.7_p1.0": "T=0.7"}.get(cfg, "T=1 p=0.9")
    print(f"{nombre:9s}" + "".join(f"{x:5.2f}" for x in fila_k))
# <<<
curvas = {cfg: [[k, round(float(np.mean([pass_at_k(len(f["muestras"]), correctas(f), k) for f in datos[cfg]["filas"]])), 4)]
                for k in range(1, len(datos[cfg]["filas"][0]["muestras"]) + 1)] for cfg in datos}
json.dump(curvas, open(os.path.join(AQUI, "..", "datos", "ep02_pass_at_k.json"), "w"))
