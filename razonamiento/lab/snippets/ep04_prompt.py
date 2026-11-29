import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import SISTEMA, reward_formato, reward_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep01_greedy.json")))
# greedy sobre los 200 problemas, generado una vez con lab/preparar_ep01.py
# >>>
print(SISTEMA.split("Ejemplo:")[0][:38] + "…")
print("Ejemplo:" + SISTEMA.split("Ejemplo:")[1])

for nombre, modo in [("etiquetas pedidas en el turno", "formato"),
                     ("system prompt con un ejemplo", "sistema")]:
    filas = datos[modo]["filas"]
    textos = [f["muestras"][0]["texto"] for f in filas]
    fmt = sum(reward_formato(t) for t in textos)
    ok = sum(reward_respuesta(t, f["respuesta"])
             for t, f in zip(textos, filas))
    print(f"{nombre}:")
    print(f"   formato {fmt:.0f}/200, acierto {ok:.0f}/200")
# <<<
