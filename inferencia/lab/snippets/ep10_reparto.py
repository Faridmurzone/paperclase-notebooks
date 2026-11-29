"""ep10: qué parte de la memoria se lleva el KV cache según cuántos usuarios hay (Qwen2.5-1.5B, fp16, GQA real)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoConfig
from _modelo import MODELOS, bytes_kv_teorico

cfg = AutoConfig.from_pretrained(MODELOS["1.5B"])
PESOS = 2.88 * 2**30                       # bytes de pesos en float16 (episodio 8)
# >>>
por_usuario = bytes_kv_teorico(cfg, n_tokens=2048)   # 2048 tokens de contexto
print(f"KV por usuario: {por_usuario / 2**20:.0f} MiB")
for U in [1, 10, 50, 239]:
    kv = U * por_usuario
    print(f"{U:3d} usuarios: KV {kv / 2**30:5.2f} GiB = "
          f"{kv / (kv + PESOS):4.0%} de la memoria usada")
# <<<
