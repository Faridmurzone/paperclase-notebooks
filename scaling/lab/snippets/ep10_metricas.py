import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

chicos = B.leer("ep10_chicos.json")   # lab/preparar_ep10.py chicos
qwen = B.leer("ep10_qwen.json")       # lab/preparar_ep10.py qwen

# >>>
# 300 líneas de código: 88 bytes de contexto, completar la siguiente
print("N sin emb.  bytes mal  exact match")
for r in chicos:
    print(f"{r['N']:>10,}  {r['errores_por_linea']:9.2f}"
          f"  {r['em']:9.1%}")
for r in qwen:                      # por tokens: sin «bytes mal»
    print(f"Qwen {r['modelo'].split('-')[1]:5s}          —  {r['em']:9.1%}")
# <<<
