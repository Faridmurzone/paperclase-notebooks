import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# misma pregunta, greedy, primeros 40 tokens (lab/preparar_ep05.py)
d = {c["config"]: c for c in json.load(open("datos/ep05.json"))["configs"]}
for nombre, corto in (("float16", "fp16"), ("int8 por fila", "int8"),
                      ("int4 g32", "4 g32"), ("int4 por fila", "4 fila"),
                      ("int3 g32 (en 4 bits)", "3 g32")):
    r = " ".join(d[nombre]["respuesta"].split())
    print(f"{corto:6s}│ {r[:50]}…")
# <<<
