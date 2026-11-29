import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, ids_chat
model, tok = cargar("0.5B", torch.float16)
ids = ids_chat(tok, "Explicá en tres frases cómo funciona un faro.")
# >>>
with torch.no_grad():
    out = model(ids, use_cache=True)                  # prefill
    past = out.past_key_values
    sig = out.logits[:, -1].argmax(-1, keepdim=True)  # [1, 1]
    print("prefill: cache de", past.get_seq_length(), "tokens")
    for paso in range(3):
        out = model(sig, past_key_values=past, use_cache=True)
        past = out.past_key_values                    # creció 1
        sig = out.logits[:, -1].argmax(-1, keepdim=True)
        print(f"paso {paso + 1}: entra {tuple(sig.shape)}, cache de",
              past.get_seq_length())
print("capas:", len(past.layers))
print("K de una capa:", tuple(past.layers[0].keys.shape))
# <<<
