"""ep06: convertir Qwen 0.5B de GQA (2 heads KV) a MQA (1) sin reentrenar, y medir perplexity."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, perplexity

model, tok = cargar("0.5B", torch.float32)
d_h = 64
# >>>
def a_mqa(modo):
    """Hook en k_proj y v_proj: las 2 heads de KV pasan a ser una sola."""
    def hook(mod, args, salida):            # salida: (1, T, 2·64)
        h = salida.unflatten(-1, (2, d_h))  # (1, T, 2, 64)
        una = h.mean(-2) if modo == "promedio" else h[..., 0, :]
        return una.unsqueeze(-2).expand_as(h).flatten(-2)   # la misma en las 2
    return hook

print(f"GQA original: ppl = {perplexity(model, tok):.2f}")
for modo in ["promedio", "primera"]:
    hs = [m.register_forward_hook(a_mqa(modo)) for capa in model.model.layers
          for m in (capa.self_attn.k_proj, capa.self_attn.v_proj)]
    print(f"MQA {modo:8s}: ppl = {perplexity(model, tok):.2f}")
    for h in hs:
        h.remove()
# <<<
