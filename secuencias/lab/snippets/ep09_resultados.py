import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
# >>>
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_recall.json")))
print(f"{'modelo':9s} {'params':>7s} {'8 pares':>8s} {'16 pares':>9s}")
for tipo in ["softmax", "lineal", "s4d", "mamba"]:
    c = {r["pares"]: r for r in R["corridas"]
         if r["tipo"] == tipo and r["n_estado"] == 16}
    print(f"{tipo:9s} {c[16]['parametros']:7d} "
          f"{c[8]['acc_token']:8.1%} {c[16]['acc_token']:9.1%}")
b = R["baseline"]
print(f"{'azar*':9s} {'':7s} {b['8']:8.1%} {b['16']:9.1%}")
print("* un valor al azar de los que aparecieron")
# <<<
