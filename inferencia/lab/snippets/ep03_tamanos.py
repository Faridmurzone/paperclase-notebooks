import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# control: un solo vector (B = 1) contra matrices cada vez más grandes
d = json.load(open("datos/ep03.json"))["tamanos"]
for r in d:
    print(f"{r['MB']:5.0f} MB  →  {r['t'] * 1000:5.2f} ms   "
          f"({r['GBs']:4.0f} GB/s)")
# <<<
