import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
pasos = leer("ep09_curvas.json")["pasos"]
# >>>
print(f"paso 1, minibatch 1: |ratio − 1| ≤ {pasos[0]['ratio_dif_paso1']:.0e}")
rec = [f["recortados"] for f in pasos]
print(f"tokens recortados: {sum(rec) / len(rec):.2%} en promedio,"
      f" {max(rec):.2%} máximo")
mixtos = [f["grupos_mixtos"] for f in pasos]
print(f"grupos con señal (de 8): {sum(mixtos[:10]) / 10:.1f} al principio,"
      f" {sum(mixtos[-10:]) / 10:.1f} al final")
print(f"tiempo por paso: {sum(f['t_total'] for f in pasos) / len(pasos):.0f} s")
# <<<
