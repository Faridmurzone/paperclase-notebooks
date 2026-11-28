"""ep01 — la tabla de embeddings de tokens del encoder multilingüe (entrenada): vecinos por coseno."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from _encoder import cargar

# >>>
tok, modelo = cargar()                   # paraphrase-multilingual-MiniLM-L12-v2
W = modelo.embeddings.word_embeddings.weight.detach()
print("tabla:", tuple(W.shape))
Wn = F.normalize(W, dim=-1)              # cada fila con norma 1


def coseno(a, b):
    i, j = tok.convert_tokens_to_ids([a, b])
    return (Wn[i] @ Wn[j]).item()


for palabra in ["▁bicicleta", "▁barato"]:
    sim = Wn @ Wn[tok.convert_tokens_to_ids(palabra)]   # contra todas las filas
    top = sim.topk(4)                    # el 1º es la palabra misma
    print(palabra, "→")
    for v, j in zip(top.values[1:], top.indices[1:]):
        print(f"   {tok.convert_ids_to_tokens(int(j)):<12} {v:.2f}")
print(f"cos(frío, caliente) = {coseno('▁frío', '▁caliente'):.2f}")
# <<<
