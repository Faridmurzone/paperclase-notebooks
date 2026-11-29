import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textwrap
import torch
from _modelo import cargar, ids_chat
model, tok = cargar("0.5B", torch.float16)
ids = ids_chat(tok, "Explicá en tres frases cómo funciona un faro.")
# >>>
seq = ids                                       # [1, T]
with torch.no_grad():
    for paso in range(24):
        logits = model(seq).logits              # forward entero
        sig = logits[0, -1].argmax()            # greedy: el más probable
        seq = torch.cat([seq, sig.view(1, 1)], dim=1)
        if sig.item() == tok.eos_token_id:      # fin de la respuesta
            break

nuevos = seq[0, ids.shape[1]:]
print(len(nuevos), "tokens nuevos, forward por cada uno")
print(textwrap.fill(tok.decode(nuevos), 56))
# <<<
