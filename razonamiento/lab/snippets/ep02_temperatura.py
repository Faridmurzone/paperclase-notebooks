import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat
tok, model = cargar()
q = "¿Cuánto es 37 * 4 + 18? Pensá paso a paso y al final escribí la respuesta."
ids = tok(prompt_chat(tok, q), return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    logits = model(ids).logits[0, -1].float().cpu()    # el mismo primer token de recién
# >>>
for T in [0.3, 0.7, 1.0, 1.5]:
    p = torch.softmax(logits / T, dim=-1)      # dividir los logits por T
    H = -(p * torch.log(p.clamp_min(1e-30))).sum()   # entropía, en nats
    n90 = int((p.sort(descending=True).values.cumsum(0) < 0.9).sum()) + 1
    top3 = " ".join(f"{x:.2f}" for x in p.topk(3).values.tolist())
    print(f"T={T:3}  top 3: {top3}  H={H:4.2f}  90 %: {n90} tokens")
# <<<
