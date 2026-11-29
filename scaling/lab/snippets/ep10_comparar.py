import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

chicos = B.leer("ep10_chicos.json")   # lab/preparar_ep10.py chicos
qwen = B.leer("ep10_qwen.json")       # lab/preparar_ep10.py qwen

# >>>
# las mismas 256 ventanas de 128 bytes del código de validación
print("modelo          N total  bits/byte")
for r in chicos[::3] + qwen:
    nombre = "Qwen " + r["modelo"].split("-")[1] if "modelo" in r else "chico"
    print(f"{nombre:9s} {r['N_total']:>13,}  {r['bpb_128']:.3f}")
for r in qwen:                      # con contexto largo (~2 KB)
    nombre = "Qwen " + r["modelo"].split("-")[1]
    print(f"{nombre:9s} contexto largo  {r['bpb_largo']:.3f}")
# <<<
