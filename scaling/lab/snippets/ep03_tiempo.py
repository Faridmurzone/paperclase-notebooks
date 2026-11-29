import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

# >>>
# medido una vez en la GPU de esta Mac (lab/preparar_ep03.py): batch de 64 × 128
tiempos = json.load(open(f"{E.DATOS}/ep03_tiempos.json"))
print("        N   ms/paso   bytes/s    TFLOP/s")
for t in tiempos:
    print(f"{t['N']:>9,} {t['ms_paso']:>8.1f} {t['tokens_s']:>10,} "
          f"{t['flops_s'] / 1e12:>8.2f}")
chico, grande = tiempos[0], tiempos[-1]
print(f"{grande['N'] / chico['N']:.0f}x más parámetros, "
      f"{grande['ms_paso'] / chico['ms_paso']:.0f}x más tiempo por paso")
# <<<
