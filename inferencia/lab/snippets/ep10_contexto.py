"""ep10: el largo del contexto también cuesta. Qwen2.5-1.5B fp16 en MPS, medido con lab/preparar_ep10.py
(mediana de 22 pasos de decode en dos rondas); acá se carga y se muestra."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep10.json")))
# >>>
print("contexto  B | KV cache  | ms/paso | tok/s")
for f in d["res"]:
    if f["B"] == 8:
        continue
    print(f"{f['L']:6d}  {f['B']:3d} | {f['MiB_kv']:5.0f} MiB | "
          f"{f['ms_paso']:6.1f}  | {f['tok_s']:5.0f}")
# <<<
