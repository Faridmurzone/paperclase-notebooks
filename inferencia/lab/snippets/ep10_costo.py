"""ep10: costo por millón de tokens generados, con el throughput medido en ep08 (Qwen2.5-1.5B, fp16, MPS)
y un precio por hora SUPUESTO para la máquina (no es un precio real de ningún proveedor)."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep08.json")))
# >>>
PRECIO_HORA = 2.0                    # dólares por hora: un supuesto
def costo_millon(tok_s):
    horas = 1e6 / tok_s / 3600       # horas para generar un millón
    return horas * PRECIO_HORA

filas = [f for f in d["res"]["1.5B"] if f["B"] in (1, 8, 32, 128)]
for f in filas:
    usd = costo_millon(f["tok_s"])
    print(f"B={f['B']:3d}: {f['ms_paso']:4.1f} ms/token  US$ {usd:4.2f} por millón")
for limite in (25, 50):              # latency máxima por token que aceptamos
    ok = [f for f in d["res"]["1.5B"] if f["ms_paso"] <= limite]
    f = max(ok, key=lambda f: f["tok_s"])
    usd = costo_millon(f["tok_s"])
    print(f"límite {limite} ms: B={f['B']}, US$ {usd:.2f} por millón")
# <<<
