import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, TEXTO_PPL
model, tok = cargar("0.5B", torch.float16)
# >>>
ids = tok(TEXTO_PPL, return_tensors="pt").input_ids.to("mps")  # [1, T]
with torch.no_grad():
    logits = model(ids).logits.float()

logp = torch.log_softmax(logits[0, :-1], dim=-1)   # predice el siguiente
nll = -logp.gather(1, ids[0, 1:, None]).squeeze(1) # −log p del real
ppl = torch.exp(nll.mean())

print("tokens del texto:", ids.shape[1])
print("−log p:", [round(v, 1) for v in nll[:6].tolist()])
print(f"promedio {nll.mean().item():.3f} → ppl {ppl.item():.2f}")
# <<<
