"""ep07: speculative decoding de verdad, Qwen2.5-0.5B propone y 1.5B verifica (fp16, MPS, con KV cache).
Medido con lab/preparar_ep07.py: 3 preguntas sintéticas, 96 tokens, 3 repeticiones; acá se carga y se muestra."""
import json
import os
import statistics as st

AQUI = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(AQUI, "..", "datos", "ep07.json")))
# >>>
print("T γ | alfa tok/fw speedup")
for temp in (0, 1):
    for gamma in (2, 4, 6):
        fs = [f for f in d["corridas"] if f["temp"] == temp and f["gamma"] == gamma]
        print(f"{temp} {gamma} | {st.mean(f['alfa'] for f in fs):.2f}"
              f"  {st.mean(f['tokens_por_forward'] for f in fs):.1f}"
              f"   x{st.median(f['speedup'] for f in fs):.2f}")
greedy = [f["iguales_greedy"] for f in d["corridas"] if f["temp"] == 0]
print("greedy idéntico:", all(greedy))
# <<<
