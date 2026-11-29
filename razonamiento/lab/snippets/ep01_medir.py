import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import generar_problemas, extraer_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep01_greedy.json")))
# las 600 generaciones greedy se hicieron una vez con lab/preparar_ep01.py (generar(), temperatura 0)
# >>>
problemas = generar_problemas(200, semilla=7, nivel=2)   # sintéticos, con solución
print(problemas[0]["pregunta"][:44] + "…")
print("respuesta correcta:", problemas[0]["respuesta"])

for modo in ["directo", "cot"]:
    filas = datos[modo]["filas"]                   # una salida greedy por problema
    aciertos = [extraer_respuesta(f["muestras"][0]["texto"], estricto=False)
                == f["respuesta"] for f in filas]
    largo = sum(f["muestras"][0]["n_tokens"] for f in filas) / len(filas)
    print(f"{modo:8s} {sum(aciertos)}/{len(filas)}"
          f" = {sum(aciertos) / len(filas):.0%}  ({largo:.0f} tokens)")
# <<<
assert [p["id"] for p in problemas] == [f["id"] for f in datos["cot"]["filas"]]
