"""ep03: resultados de preparar_ep03.py: copiar 2 símbolos después de E tokens vacíos (d = 32, 1000 pasos)."""
import json
import os

DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "ep03_espera.json")
# >>>
res = json.load(open(DATOS))           # lo calculó preparar_ep03.py
esperas = list(next(iter(res.values())))
print("acc por secuencia   espera:", "   ".join(f"{e:>4}" for e in esperas))
for modelo, por_espera in res.items():
    accs = [por_espera[e][-1]["acc_secuencia"] for e in esperas]
    print(f"{modelo:14s}            ", "   ".join(f"{a:4.2f}" for a in accs))
# <<<
