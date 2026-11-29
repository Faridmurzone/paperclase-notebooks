import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar
from _cuant import LinealCuant, cuantizar_modelo, bytes_modelo
# >>>
model, tok = cargar("0.5B", torch.float16)
emb = model.model.embed_tokens.weight                # = lm_head (atados)
antes = bytes_modelo(model)

n = cuantizar_modelo(model, bits=4, grupo=32)        # 7 lineales × 24
despues = bytes_modelo(model)
lin = sum(bytes_modelo(m) for m in model.modules()
          if isinstance(m, LinealCuant))

MB = 1e6
print(f"capas reemplazadas: {n}")
print(f"antes  : {antes / MB:6.0f} MB (float16)")
print(f"después: {despues / MB:6.0f} MB  → {antes / despues:.2f}× más chico")
print(f"  lineales int4 g32: {lin / MB:5.0f} MB")
print(f"  embedding float16: {emb.numel() * 2 / MB:5.0f} MB")
# <<<
