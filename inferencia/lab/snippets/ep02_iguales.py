import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, ids_chat, generar
model, tok = cargar("0.5B", torch.float16)
ids = ids_chat(tok, "Explicá en tres frases cómo funciona un faro.")
# >>>
# generar() de lab/snippets/_modelo.py: el mismo loop greedy,
# con cache (un token por forward) o sin cache (todo cada vez)
con, _ = generar(model, ids, 40, cache=True)
sin, _ = generar(model, ids, 40, cache=False)

print("40 tokens con cache == sin cache:", con == sin)
print(repr(tok.decode(con[:12])))
# <<<
