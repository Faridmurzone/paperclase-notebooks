import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat
tok, model = cargar()
q = "¿Cuánto es 37 * 4 + 18? Pensá paso a paso y al final escribí la respuesta."
# >>>
ids = tok(prompt_chat(tok, q), return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    logits = model(ids).logits[0, -1]         # 151 936 números
p = torch.softmax(logits, dim=-1)

top = torch.topk(p, 5)
for prob, i in zip(top.values, top.indices):
    print(f"{tok.decode(i)!r:12} logit {logits[i]:5.1f}   p = {prob:.3f}")
print(f"esos 5 suman {top.values.sum():.2f}; el resto, {1 - top.values.sum():.2f}")
# <<<
