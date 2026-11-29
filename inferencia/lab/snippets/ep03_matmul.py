import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# W de 16384 × 8192 en float16 (268 MB) por B vectores: x @ W.T
d = json.load(open("datos/ep03.json"))["matmul"]["barrido"]
print("    B   tiempo  FLOPs/byte  TFLOPS")
for r in d:
    if r["B"] in (1, 4, 16, 64, 128, 1024):
        print(f"{r['B']:5d} {r['t'] * 1000:6.2f} ms {r['intensidad']:8.0f}"
              f"   {r['TFLOPs']:5.2f}")
# <<<
