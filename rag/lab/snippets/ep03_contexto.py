"""ep03 — la misma palabra da vectores distintos según la frase (embeddings contextuales)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from _encoder import cargar

tok, modelo = cargar()
frases = ["Lubricá la cadena cada 300 km.",
          "Cambiá la cadena cuando está estirada.",
          "La cadena de locales abre los domingos."]
# >>>
def vector_de(frase, palabra, capa):
    b = tok(frase, return_tensors="pt")
    pos = tok.convert_ids_to_tokens(b["input_ids"][0]).index(palabra)
    with torch.no_grad():
        hs = modelo(**b, output_hidden_states=True).hidden_states
    return hs[capa][0, pos]               # capa 0 = la tabla (+ posición)


print("        bici–bici  bici–locales")
for capa in [0, 12]:
    v = [vector_de(f, "▁cadena", capa) for f in frases]
    c01 = F.cosine_similarity(v[0], v[1], dim=0)
    c02 = F.cosine_similarity(v[0], v[2], dim=0)
    print(f"capa {capa:>2}:   {c01:.2f}       {c02:.2f}")
# <<<
