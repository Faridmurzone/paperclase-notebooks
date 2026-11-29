"""ep06: el KV cache real de Qwen 0.5B guarda 2 heads, no 14."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, bytes_kv, bytes_kv_teorico, TEXTO_PPL

model, tok = cargar("0.5B", torch.float16)
dev = next(model.parameters()).device
# >>>
att = model.model.layers[0].self_attn
print("q_proj:", tuple(att.q_proj.weight.shape))
print("k_proj, v_proj:", tuple(att.k_proj.weight.shape))
ids = tok(TEXTO_PPL, return_tensors="pt").input_ids.to(dev)
with torch.no_grad():
    past = model(ids, use_cache=True).past_key_values   # prefill
T = ids.shape[1]
print("keys capa 0:", tuple(past.layers[0].keys.shape))
real = bytes_kv(past)
print(f"KV: {real/2**20:.2f} MiB, {real/T/1024:.0f} KiB/token")
mha = bytes_kv_teorico(model.config, T) * 14 // 2   # 14 heads KV
print(f"con MHA: {mha/2**20:.2f} MiB")
# <<<
