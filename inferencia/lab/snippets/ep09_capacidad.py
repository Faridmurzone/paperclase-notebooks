"""ep09: cuántos pedidos simultáneos entran en un presupuesto de KV cache, reservando contiguo o con páginas."""
import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoConfig
from _modelo import MODELOS, bytes_kv_teorico

random.seed(1)
cfg = AutoConfig.from_pretrained(MODELOS["1.5B"])
# >>>
por_token = bytes_kv_teorico(cfg, 1)            # 2·28·2·128·2 bytes
presupuesto = 8 * 2**30                         # 8 GiB para el cache
tokens = presupuesto // por_token
print(f"Qwen 1.5B: {por_token // 1024} KiB por token")
print(f"en 8 GiB: {tokens} tokens")
MAX_LEN, BLOQUE = 4096, 16
print(f"contiguo ({MAX_LEN}): {tokens // MAX_LEN} pedidos")
# con páginas: entran pedidos mientras alcancen las páginas que de verdad usan
largos = [random.randint(20, 400) + random.randint(10, 800) for _ in range(10_000)]
usadas, n = 0, 0
while usadas + -(-largos[n] // BLOQUE) <= tokens // BLOQUE:
    usadas += -(-largos[n] // BLOQUE)
    n += 1
print(f"páginas de {BLOQUE}: {n} pedidos")
print(f"largo medio: {sum(largos[:n]) // n} tokens")
# <<<
