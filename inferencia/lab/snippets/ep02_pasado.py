import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar, ids_chat
model, tok = cargar("0.5B", torch.float32, "cpu")
ids = ids_chat(tok, "Explicá en tres frases cómo funciona un faro.", "cpu")
# >>>
T = ids.shape[1]                                   # 42 tokens
nuevo = torch.tensor([[tok.encode("Un")[0]]])
mas_uno = torch.cat([ids, nuevo], dim=1)           # 43 tokens

with torch.no_grad():
    a = model(ids, use_cache=True).past_key_values
    b = model(mas_uno, use_cache=True).past_key_values

for capa in (0, 12, 23):
    K_a = a.layers[capa].keys                      # [1, 2, 42, 64]
    K_b = b.layers[capa].keys[:, :, :T]            # los mismos 42
    print(f"capa {capa:2d}: diferencia máx = "
          f"{(K_a - K_b).abs().max().item():.1e}")
print("K de una capa:", tuple(K_a.shape))
# <<<
