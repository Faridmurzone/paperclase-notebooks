import json, os, sys
from collections import Counter
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import recompensa, reward_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep04_muestras.json")))["sistema"]
# >>>
def J_estimado(fila):                      # promedio de 8 rewards
    r = [recompensa(m["texto"], fila["respuesta"])
         for m in fila["muestras"]]
    return sum(r) / len(r), r

J1, r1 = J_estimado(datos["filas"][1])
print("rewards:", " ".join(f"{x:.1f}" for x in r1))
print(f"Ĵ = {J1:.2f}")

aciertos = [sum(reward_respuesta(m["texto"], f["respuesta"])
                for m in f["muestras"]) for f in datos["filas"]]
hist = Counter(int(a) for a in aciertos)
print("aciertos de 8 → problemas")
print("  ", "  ".join(f"{k}:{v}" for k, v in sorted(hist.items())))
print("con al menos uno:", sum(a > 0 for a in aciertos), "de 100")
# <<<
