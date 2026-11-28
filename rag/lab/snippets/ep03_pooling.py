"""ep03 — mean pooling con la attention mask, y qué pasa si se promedia también el padding."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from _encoder import cargar, embeber

tok, modelo = cargar()
frases = ["El casco es obligatorio.",
          "Guardá las baterías bajo techo, entre 10 y 25 grados, con 60 por ciento de carga."]
# >>>
b = tok(frases, padding=True, return_tensors="pt")
with torch.no_grad():
    H = modelo(**b).last_hidden_state          # (2, T, 384)
m = b["attention_mask"].unsqueeze(-1).float()  # 1 real, 0 relleno
bien = (H * m).sum(1) / m.sum(1)               # solo tokens reales
mal = H.mean(1)                                # promedio con relleno
e = F.normalize(bien, dim=-1)                  # largo 1
c = F.cosine_similarity(bien, mal, dim=-1)     # una por frase
print("mask corta:", "".join(map(str, b["attention_mask"][0].tolist())))
print("cos(bien, mal):", c.numpy().round(3))
print("largo:", bien.norm(dim=-1).numpy().round(2),
      "→", e.norm(dim=-1).numpy().round(2))
print("igual a embeber():",
      torch.allclose(e, torch.tensor(embeber(frases)), atol=1e-5))
# <<<
