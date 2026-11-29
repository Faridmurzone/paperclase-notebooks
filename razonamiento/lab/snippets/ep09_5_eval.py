import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
# >>>
ev = leer("ep09_eval.json")                 # 64 problemas que no se entrenaron
print(f"{'':16}{'antes':>8}{'después':>9}")
for clave, nombre in [("acierto", "acierto"), ("acierto_laxo", "acierto laxo"),
                      ("formato", "formato"), ("largo", "largo (tokens)")]:
    a, d = ev["antes"]["greedy"][clave], ev["despues"]["greedy"][clave]
    if clave == "largo":
        print(f"{nombre:16}{a:8.0f}{d:9.0f}")
    else:
        print(f"{nombre:16}{a:8.0%}{d:9.0%}")
# <<<
