import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
# >>>
curvas = leer("ep09_curvas.json")          # lo que guardó preparar_ep09.py
pasos = curvas["pasos"]                    # una fila por paso de GRPO
print("paso  reward  formato  acierto  largo   KL")
for f in pasos:
    if f["paso"] in (1, 10, 20, 30, 45, 60):
        print(f"{f['paso']:4}  {f['reward']:6.2f}  {f['formato']:7.0%}"
              f"  {f['acierto']:7.0%}  {f['largo']:5.0f}  {f['kl']:.3f}")
# <<<
