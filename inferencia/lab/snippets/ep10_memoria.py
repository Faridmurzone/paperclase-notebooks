"""ep10: cuántos usuarios entran en 16 GiB (supuesto) con Qwen2.5-1.5B, sumando las técnicas de la serie.
Pesos y KV cache por token salen de la config real; int4 con grupos de 32 = 4,5 bits por peso en las lineales."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from _modelo import MODELOS, bytes_kv_teorico

cfg = AutoConfig.from_pretrained(MODELOS["1.5B"])
with torch.device("meta"):                       # solo la forma, sin pesos
    m = AutoModelForCausalLM.from_config(cfg)
lineales = sum(p.numel() for n, p in m.named_parameters() if n.endswith("proj.weight"))
resto = sum(p.numel() for p in m.parameters()) - lineales
# >>>
GiB, MEM, CTX = 2**30, 16 * 2**30, 2048          # memoria y contexto por usuario
pesos16 = 2 * (lineales + resto)                 # float16
pesos4 = lineales * 4.5 / 8 + 2 * resto          # int4 g32; embedding en fp16
gqa = bytes_kv_teorico(cfg, 1)                   # 28 KiB por token
mha = gqa * cfg.num_attention_heads // cfg.num_key_value_heads
casos = [("fp16 MHA reserva", pesos16, mha, 4096),
         ("fp16 GQA reserva", pesos16, gqa, 4096),
         ("fp16 GQA páginas", pesos16, gqa, CTX),
         ("int4 GQA páginas", pesos4, gqa, CTX)]
print("caso              pesos     usuarios")
for nombre, pesos, kv, tokens in casos:
    usuarios = int((MEM - pesos) // (kv * tokens))
    print(f"{nombre}  {pesos / GiB:4.2f} GiB  {usuarios:4d}")
# <<<
