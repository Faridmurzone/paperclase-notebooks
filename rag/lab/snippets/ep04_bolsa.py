"""ep04 — el encoder mínimo: tabla propia al azar + mean pooling + normalizar (igual a Bolsa de lab/preparar_ep04.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from _encoder import cargar

tok, _ = cargar()            # solo el tokenizer: cortar en pedazos
torch.manual_seed(0)
# >>>
class Bolsa(nn.Module):
    def __init__(self, vocab=250002, d=64):
        super().__init__()
        self.tabla = nn.Embedding(vocab, d)        # al azar, propia

    def forward(self, ids, mask):
        m = mask.unsqueeze(-1).float()
        e = (self.tabla(ids) * m).sum(1) / m.sum(1)
        return F.normalize(e, dim=-1)


modelo = Bolsa()
textos = ["solución para E-714", "ficha QX-745"]
b = tok(textos, padding=True, return_tensors="pt")
e = modelo(b["input_ids"], b["attention_mask"])
print("parámetros:", sum(p.numel() for p in modelo.parameters()))
print("salida:", tuple(e.shape))
print("largos:", e.norm(dim=-1).detach().numpy().round(2))
# <<<
