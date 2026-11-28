"""ep01 — nn.Embedding es lo mismo que multiplicar un one-hot por la tabla W."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from _corpus import DOCS, texto_doc
from _encoder import tokenizar

palabras = sorted({w for d in DOCS for w in tokenizar(texto_doc(d))})
idx = {w: i for i, w in enumerate(palabras)}
V = len(palabras)
torch.manual_seed(0)
# >>>
emb = torch.nn.Embedding(V, 4)          # V filas de 4 números, al azar
i = torch.tensor([idx["bici"]])
one_hot = torch.zeros(1, V)
one_hot[0, i] = 1.0

por_tabla = emb(i)                       # buscar la fila i
por_producto = one_hot @ emb.weight      # (1 × V) @ (V × 4)
print("W:", tuple(emb.weight.shape))
print("emb(bici)    =", por_tabla.detach().numpy().round(3))
print("one_hot @ W  =", por_producto.detach().numpy().round(3))
print("iguales:", torch.equal(por_tabla, por_producto))
# <<<
