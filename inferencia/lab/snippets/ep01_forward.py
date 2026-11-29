import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, ids_chat
model, tok = cargar("0.5B", torch.float16)
ids = ids_chat(tok, "Explicá en tres frases cómo funciona un faro.")
# >>>
with torch.no_grad():
    logits = model(ids).logits            # un forward con todo el prompt
print("logits:", tuple(logits.shape))     # [batch, T, vocabulario]

ultimo = logits[0, -1].float()            # solo importa la última fila
probs = torch.softmax(ultimo, dim=-1)
top = probs.topk(5)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode(i)!r:>6} logit {ultimo[i]:5.2f}  p {p:.3f}")
# <<<
