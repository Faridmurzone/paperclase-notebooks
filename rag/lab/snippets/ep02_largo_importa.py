"""ep02 — en la tabla de MiniLM, el producto punto premia a los vectores largos."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch.nn.functional as F
from _encoder import cargar

tok, modelo = cargar()
nombre = tok.convert_ids_to_tokens
# >>>
W = modelo.embeddings.word_embeddings.weight.detach()
i = tok.convert_tokens_to_ids("▁bicicleta")
Wn = F.normalize(W, dim=-1)
medidas = {"dot": W @ W[i],
           "cos": Wn @ Wn[i],
           "dist": -(W - W[i]).norm(dim=-1)}   # menos: cerca = alto
for m, s in medidas.items():
    top = s.topk(4).indices[1:]                # sin la palabra misma
    print(f"{m}:")
    print("  ", ", ".join(nombre(int(j)).lstrip("▁") for j in top))
largo = W.norm(dim=-1)
for w in ["▁bike", "▁biciclete"]:
    print(f"largo de {w.lstrip('▁')}: {largo[tok.convert_tokens_to_ids(w)]:.2f}")
# <<<
