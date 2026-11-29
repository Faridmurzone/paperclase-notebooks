import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, bytes_kv, TEXTO_PPL
model, tok = cargar("0.5B", torch.float16)
# >>>
c = model.config
L, h_kv = c.num_hidden_layers, c.num_key_value_heads
d_h = c.hidden_size // c.num_attention_heads
por_token = 2 * L * h_kv * d_h * 2              # K y V, float16
print(f"capas {L}, kv heads {h_kv}, d_h {d_h}")
print(f"KV cache: {por_token} bytes/token")

ids = tok(TEXTO_PPL * 4, return_tensors="pt").input_ids[:, :1000]
with torch.no_grad():
    past = model(ids.to("mps"), use_cache=True).past_key_values
print(f"1000 tokens, medido : {bytes_kv(past) / 2**20:.2f} MiB")
print(f"1000 tokens, fórmula: {1000 * por_token / 2**20:.2f} MiB")
print(f"32768 tokens: {32768 * por_token / 2**20:.0f} MiB")
# <<<
