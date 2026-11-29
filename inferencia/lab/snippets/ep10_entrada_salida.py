"""ep10: un token de entrada (prefill) contra uno de salida (decode), con lo medido en ep08 (Qwen2.5-1.5B, fp16, MPS)."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep08.json")))
PRECIO_HORA = 2.0                          # el mismo supuesto
costo = lambda tok_s: 1e6 / tok_s / 3600 * PRECIO_HORA
# >>>
filas = {f["B"]: f for f in d["res"]["1.5B"]}
for B in (1, 128):
    f = filas[B]
    entrada, salida = costo(f["tok_s_prefill"]), costo(f["tok_s"])
    print(f"B={B:3d}: entrada US$ {entrada:.2f}/M, salida US$ {salida:.2f}/M")
    print(f"       un token de salida cuesta {salida / entrada:.0f} de entrada")
# <<<
