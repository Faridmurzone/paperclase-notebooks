import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(AQUI, ".."))
# >>>
# prompts de T tokens: cuánto tarda el prefill y cuánto un paso de decode
d = json.load(open("datos/ep01.json"))
print("    T   prefill   tokens/s   decode")
for f in d["barrido"]:
    T, pre, dec = f["T"], f["t_prefill"], f["t_decode"]
    print(f"{T:5d} {pre * 1000:7.1f} ms {T / pre:8.0f}  {dec * 1000:6.2f} ms")
# <<<
