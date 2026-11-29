"""ep06: leer la config real de Qwen y calcular cuánto ocupa el KV cache por token."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoConfig

# >>>
for nombre in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    c = AutoConfig.from_pretrained(nombre)
    d_h = c.hidden_size // c.num_attention_heads   # dimensión de cada head
    capas, h_q, h_kv = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads
    # K y V (×2), por capa, por head de KV, d_h números de 2 bytes (bf16)
    kv_gqa = 2 * capas * h_kv * d_h * 2
    kv_mha = 2 * capas * h_q * d_h * 2   # si cada head tuviera su K y V
    print(f"{nombre.split('-')[1]}: {capas} capas, {h_q} Q, {h_kv} KV, d_h {d_h}")
    print(f"  GQA {kv_gqa/1024:.0f} KiB, MHA {kv_mha/1024:.0f} KiB "
          f"(×{kv_mha//kv_gqa})")
# <<<
