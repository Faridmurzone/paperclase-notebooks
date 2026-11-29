import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# lab/preparar_ep02.py: 300 tokens; por paso, la mejor de 5 corridas
d = json.load(open("datos/ep02.json"))
c, s = d["con"], d["sin"]
print(f"prompt {d['T_prompt']}, nuevos {d['n']}, iguales: {d['iguales']}")
for nombre, r in (("con cache", c), ("sin cache", s)):
    p = r["t_pasos"]
    print(f"{nombre}: total {r['t_total']:4.1f} s")
    print(f"  paso 1 {p[0] * 1000:4.1f} ms, último {p[-1] * 1000:4.1f} ms")
print(f"sin cache: {s['t_total'] / c['t_total']:.1f} veces más lento")
# <<<
