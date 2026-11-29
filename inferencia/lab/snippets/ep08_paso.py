"""ep08: un paso de decode con batch: B secuencias avanzan un token cada una, con UNA lectura de los pesos."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, TEXTO_PPL

model, tok = cargar("1.5B", torch.float16)
dev = next(model.parameters()).device
# >>>
B, T = 8, 128
ids = tok(TEXTO_PPL, return_tensors="pt").input_ids[:, :T].to(dev)
ids = ids.repeat(B, 1)                       # (B, T): 8 secuencias
with torch.no_grad():
    out = model(ids, use_cache=True)         # prefill de las 8 juntas
    sig = out.logits[:, -1:].argmax(-1)      # (B, 1): un token por secuencia
    out = model(sig, past_key_values=out.past_key_values, use_cache=True)
print("entrada del paso:", tuple(sig.shape))
print("logits:", tuple(out.logits.shape))
print("keys capa 0:", tuple(out.past_key_values.layers[0].keys.shape))
W = model.model.layers[0].mlp.up_proj.weight
print("up_proj:", tuple(W.shape), "una sola")
# <<<
