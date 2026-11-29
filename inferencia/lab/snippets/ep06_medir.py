"""ep06: el mismo modelo con cache GQA o «MHA equivalente» (14 heads de KV copiadas): memoria y tiempo de decode.
Medido en esta Mac con lab/preparar_ep06.py (contexto 4096, fp16, MPS); acá solo se carga y se muestra."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep06.json")))
# >>>
print(f"pesos del modelo: {d['MiB_pesos']:.0f} MiB · contexto 4096 tokens")
print(" B | KV GQA  KV MHA  | ms/paso GQA  MHA | mismos tokens")
for f in d["res"]:
    g, m = f["GQA"], f["MHA"]
    print(f"{f['B']:2d} | {g['MiB_kv']:5.0f}  {m['MiB_kv']:6.0f}  |"
          f"   {g['ms']:5.1f}   {m['ms']:5.1f}  | {f['iguales']}")
# <<<
