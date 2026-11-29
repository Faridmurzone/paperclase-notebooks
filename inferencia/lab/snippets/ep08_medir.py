"""ep08: throughput contra latency según el tamaño del batch, Qwen2.5-1.5B fp16 en MPS.
Medido con lab/preparar_ep08.py (prompt de 128 tokens, mediana de los pasos de decode); acá se carga y se muestra."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep08.json")))
# >>>
filas = d["res"]["1.5B"]
base = filas[0]
print("  B | ms por paso | tokens/s | x throughput")
for f in filas:
    if f["B"] not in (1, 4, 8, 32, 128):
        continue
    print(f"{f['B']:3d} | {f['ms_paso']:8.1f}    | {f['tok_s']:7.0f}  |"
          f" {f['tok_s'] / base['tok_s']:5.1f}")
# <<<
