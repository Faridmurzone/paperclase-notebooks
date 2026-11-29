"""ep07: la regla con las distribuciones reales de Qwen 0.5B (draft) y 1.5B (target) para el token siguiente."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, ids_chat

draft, tok = cargar("0.5B", torch.float32)
target, _ = cargar("1.5B", torch.float32)
ids = ids_chat(tok, "Explicá en tres frases cómo funciona un faro.")
# >>>
with torch.no_grad():                         # temperatura 1: softmax de los logits
    q = draft(ids).logits[0, -1].cpu().double().softmax(-1)
    p = target(ids).logits[0, -1].cpu().double().softmax(-1)
print("vocabulario:", p.shape[0], q.shape[0])
for nombre, dist in [("target", p), ("draft ", q)]:
    top = dist.topk(3)
    print(nombre, " | ".join(f"{tok.decode(i)} {v:.3f}" for v, i in
                             zip(top.values.tolist(), top.indices.tolist())))
alfa = torch.minimum(p, q).sum()              # tasa de aceptación esperada
resto = (p - q).clamp(min=0) / (1 - alfa)     # norm(max(0, p - q))
reconstruida = torch.minimum(p, q) + (1 - alfa) * resto
print(f"alfa = {alfa:.3f}")
print(f"max |reconstruida - p| = {(reconstruida - p).abs().max():.1e}")
# <<<
