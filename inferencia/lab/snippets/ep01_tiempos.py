import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# medido con lab/preparar_ep01.py: mediana de 5 corridas en esta Mac
d = json.load(open("datos/ep01.json"))
pre, dec = d["t_prefill"], d["t_decode_tok"]

print(f"prompt {d['T_prompt']} tok, respuesta {d['n']} tok")
print(f"prefill: {pre * 1000:5.1f} ms")
print(f"decode : {dec * 1000:5.1f} ms/token = {1 / dec:.0f} tok/s")
total = pre + (d["n"] - 1) * dec
print(f"total  : {total * 1000:5.0f} ms ({1 - pre / total:.0%} decode)")
# <<<
