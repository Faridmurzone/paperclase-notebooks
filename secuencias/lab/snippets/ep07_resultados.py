import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
# >>>
ruta = os.path.join(AQUI, "..", "datos", "ep07_copia_selectiva.json")
R = json.load(open(ruta))
print(f"{'modelo':20s} {'params':>7s} {'acierto en el paso':>20s}")
print(f"{'':20s} {'':7s} {'2000':>8s} {'8000':>8s}")
for nombre, m in R["modelos"].items():
    acc = {h["paso"]: h["acc_secuencia"] for h in m["historia"]}
    ocho = f"{acc[8000]:8.1%}" if 8000 in acc else f"{'—':>8s}"
    print(f"{nombre:20s} {m['parametros']:7d} {acc[2000]:8.1%} {ocho}")
# <<<
