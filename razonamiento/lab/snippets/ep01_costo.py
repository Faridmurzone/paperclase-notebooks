import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _qwen import cargar
tok, model = cargar()
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep01_greedy.json")))
def tokens_promedio(modo):
    f = datos[modo]["filas"]
    return sum(x["muestras"][0]["n_tokens"] for x in f) / len(f)
# >>>
N = sum(p.numel() for p in model.parameters())   # parámetros
por_token = 2 * N              # ≈ una multiplicación y una suma por peso

print(f"por token: {por_token / 1e9:.2f} GFLOPs")
for modo in ["directo", "cot"]:
    T = tokens_promedio(modo)                     # tokens generados
    print(f"{modo:8s} {T:4.0f} tokens → {T * por_token / 1e9:4.0f} GFLOPs")
razon = tokens_promedio("cot") / tokens_promedio("directo")
print(f"chain of thought: {razon:.0f} veces más cómputo")
# <<<
