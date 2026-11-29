"""ep01: lo que midió preparar_ep01.py en esta Mac (CPU, 4 threads, float32; medianas)."""
import json
import os

DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "ep01_costos.json")
# >>>
r = json.load(open(DATOS))       # medianas de 15 y 5 repeticiones
print("    n  con cache  sin cache    KV cache")
for n in r["largos"]:
    n = str(n)
    print(f"{n:>5}  {r['decode_ms'][n]:6.1f} ms  {r['prefill_ms'][n]:6.0f} ms"
          f"  {r['kv_bytes'][n] / 2**20:6.1f} MiB")
# <<<
