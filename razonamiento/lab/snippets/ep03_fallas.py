import json, os, sys
from collections import Counter
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import extraer_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep02_muestras.json")))["T1.0_p0.9"]["filas"]
greedy = json.load(open(os.path.join(AQUI, "..", "datos", "ep01_greedy.json")))["cot"]["filas"][:100]
def votar(respuestas):
    validas = [a for a in respuestas if a is not None]
    return Counter(validas).most_common(1)[0][0] if validas else None
# >>>
tabla = Counter()
for f, g in zip(datos, greedy):            # los mismos 100 problemas
    resp = [extraer_respuesta(m["texto"], estricto=False)
            for m in f["muestras"]]
    voto_ok = votar(resp) == f["respuesta"]
    greedy_ok = (extraer_respuesta(g["muestras"][0]["texto"], estricto=False)
                 == f["respuesta"])
    estaba = f["respuesta"] in resp       # ¿alguna de las 16 acertó?
    tabla[(greedy_ok, voto_ok)] += 1
    if estaba and not voto_ok:
        tabla["estaba y perdió"] += 1
print("greedy bien, voto bien:", tabla[(True, True)])
print("solo el voto:          ", tabla[(False, True)])
print("solo greedy:           ", tabla[(True, False)])
print("ninguno:               ", tabla[(False, False)])
print("estaba y perdió el voto: ", tabla["estaba y perdió"])
# <<<
