import json, os, sys
from collections import Counter
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import extraer_respuesta, generar_problemas
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep02_muestras.json")))["T1.0_p0.9"]
I = 1                                            # un problema del set
fila = datos["filas"][I]
# >>>
def votar(respuestas):                # la más repetida; None no vota
    validas = [a for a in respuestas if a is not None]
    if not validas:
        return None
    return Counter(validas).most_common(1)[0][0]   # empate: la primera vista

problema = generar_problemas(200, semilla=7, nivel=2)[I]
print(problema["cuenta"], "=", problema["respuesta"])
respuestas = [extraer_respuesta(m["texto"], estricto=False)
              for m in fila["muestras"]]          # 16 cadenas, T=1, top-p 0.9
print("respuestas:", *respuestas[:8])
print("           ", *respuestas[8:])
print("conteo:", "  ".join(f"{a}×{c}" for a, c in Counter(respuestas).most_common(3)))
print("voto:", votar(respuestas))
# <<<
