"""ep03 — el tokenizer del encoder multilingüe: SentencePiece y dos tokens especiales."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _encoder import cargar

tok, modelo = cargar()
# >>>
frase = "La QX-745 Picaflor pesa 12,4 kg"
b = tok(frase)
piezas = tok.convert_ids_to_tokens(b["input_ids"])
print(len(piezas), "tokens")
print(" ".join(piezas[:8]))
print(" ".join(piezas[8:]))
print("ids:", b["input_ids"][:6], "...")
print("vocabulario:", tok.vocab_size)
# <<<
