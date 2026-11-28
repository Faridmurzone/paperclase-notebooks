"""ep03 — el transformer devuelve un vector por token, no uno por frase."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from _encoder import cargar

tok, modelo = cargar()
# >>>
frase = "El envío es gratis en compras de más de 150 dólares."
b = tok([frase], return_tensors="pt")
with torch.no_grad():
    salida = modelo(**b)
H = salida.last_hidden_state            # un vector por token
print("input_ids:", tuple(b["input_ids"].shape))
print("H:", tuple(H.shape))
print("capas:", modelo.config.num_hidden_layers,
      " heads:", modelo.config.num_attention_heads)
print("parámetros:", sum(p.numel() for p in modelo.parameters()))
print("en la tabla:", modelo.embeddings.word_embeddings.weight.numel())
# <<<
