import os, sys, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
# >>>
ejemplos = leer("ep09_ejemplos.json")        # greedy, antes y después
e = next(x for x in ejemplos if x["r_antes"] == 0 and x["r_despues"] == 1.5)
print(e["cuenta"], "=", e["respuesta"])
for cuando in ("antes", "despues"):
    texto = " ".join(e[cuando].split())       # sin saltos de línea
    print(f"{cuando} (r = {e['r_' + cuando]}):")
    print(textwrap.shorten(texto, 120, placeholder=" …"))
# <<<
