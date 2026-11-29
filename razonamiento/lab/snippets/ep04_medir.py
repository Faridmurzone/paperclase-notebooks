import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import reward_formato, reward_respuesta, recompensa
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep04_muestras.json")))["sistema"]
# 8 muestras por problema, 100 problemas, T=1 y top-p 0.9 (lab/preparar_ep04.py)
# >>>
pares = [(m["texto"], f["respuesta"])
         for f in datos["filas"] for m in f["muestras"]]
n = len(pares)
fmt = sum(reward_formato(t) for t, c in pares) / n
estricto = sum(reward_respuesta(t, c) for t, c in pares) / n
flexible = sum(reward_respuesta(t, c, estricto=False)
               for t, c in pares) / n
total = sum(recompensa(t, c) for t, c in pares) / n
print(f"{n} respuestas")
print(f"formato correcto:          {fmt:.0%}")
print(f"acierto, verificador:      {estricto:.0%}")
print(f"acierto, último número:    {flexible:.0%}")
print(f"reward promedio:           {total:.2f} de 1.5")
pierden = [t for t, c in pares                  # bien, pero no cobran
           if reward_respuesta(t, c, False) and not reward_respuesta(t, c)]
print(f"sin cobrar: {len(pierden)}"
      f" (sin etiqueta {sum('<answer>' not in t for t in pierden)},"
      f" varias {sum(t.count('<answer>') > 1 for t in pierden)})")
# <<<
