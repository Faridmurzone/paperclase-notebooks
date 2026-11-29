import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# lab/preparar_ep05.py: perplexity, bytes reales y velocidad del decode
# (velocidad: mediana de los pasos, la mejor de 5 corridas, esta Mac)
d = json.load(open("datos/ep05.json"))
print("config        ppl   MB  tok/s")
for c in d["configs"]:
    nombre = c["config"].replace("por fila", "fila").replace(" (en 4 bits)", "*").replace(" asim", " as")
    print(f"{nombre:11s} {c['ppl']:6.2f} {c['bytes'] / 1e6:4.0f} {c['tok_s']:6.1f}")
# <<<
