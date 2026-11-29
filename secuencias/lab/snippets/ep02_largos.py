"""ep02: resultados de preparar_ep02.py (la misma RNN, d = 64, 1500 pasos, copiando secuencias de distinto largo)."""
import json
import os

DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "ep02_largos.json")
# >>>
res = json.load(open(DATOS))          # lo calculó preparar_ep02.py
print("largo  acc token  acc secuencia")
for largo, historia in res.items():
    final = historia[-1]              # después de 1500 pasos
    print(f"{largo:>5}  {final['acc_token']:9.2f}  "
          f"{final['acc_secuencia']:13.2f}")
print("al azar: 1/8 =", 1 / 8)
# <<<
