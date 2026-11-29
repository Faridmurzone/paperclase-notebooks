"""ep01: cuántos bytes ocupa la KV cache de pythia-160m, medidos en los tensores."""
import torch
from transformers import AutoModelForCausalLM

torch.manual_seed(0)
# >>>
m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m",
                                         dtype=torch.float32)
c = m.config
ids = torch.randint(100, 50000, (1, 512))    # 512 tokens al azar
with torch.no_grad():
    cache = m(ids, use_cache=True).past_key_values
capa0 = cache.layers[0]
print("keys de una capa:", tuple(capa0.keys.shape))
medido = sum(t.numel() * t.element_size()
             for capa in cache.layers for t in (capa.keys, capa.values))
cuenta = 2 * c.num_hidden_layers * c.hidden_size * 4 * 512
print(f"medido {medido:,} B")
print(f"cuenta {cuenta:,} B")
print(f"por token {medido // 512:,} B = {medido / 512 / 1024:.0f} KiB")
# <<<
