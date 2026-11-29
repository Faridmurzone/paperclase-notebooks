import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat
tok, model = cargar()
q = "¿Cuánto es 37 * 4 + 18? Pensá paso a paso y al final escribí la respuesta."
ids = tok(prompt_chat(tok, q), return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    logits = model(ids).logits[0, -1].float().cpu()
torch.manual_seed(0)
# >>>
def top_p(logits, p=0.9, T=1.0):
    probs = torch.softmax(logits / T, dim=-1)
    orden = probs.argsort(descending=True)
    acum = probs[orden].cumsum(0)
    corte = int((acum < p).sum()) + 1          # el núcleo: lo mínimo que llega a p
    nucleo = orden[:corte]
    q = torch.zeros_like(probs)
    q[nucleo] = probs[nucleo] / probs[nucleo].sum()   # renormalizar
    return q, corte

q, corte = top_p(logits, p=0.9)
print(f"núcleo: {corte} de {len(logits)} tokens")
print("p('Cl') antes/después:",
      f"{torch.softmax(logits, -1).max():.3f} → {q.max():.3f}")
muestras = torch.multinomial(q, 8, replacement=True)
print("8 muestras:", " ".join(tok.decode(i) for i in muestras))
# <<<
