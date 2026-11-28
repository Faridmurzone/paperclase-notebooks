import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _chunks import LARGOS
from _encoder import cargar, MAX_LEN

# >>>
tok, _ = cargar()                     # el tokenizer de MiniLM
for L in LARGOS[:5]:                  # los cinco documentos más largos
    texto = L["titulo"] + ". " + " ".join(L["palabras"])
    n = len(tok(texto)["input_ids"])  # tokens, con [CLS] y [SEP]
    print(f"{L['titulo']:21} {len(L['palabras']):5} palabras "
          f"{n:5} tokens  ve {min(1, MAX_LEN / n):4.0%}")
print(f"MiniLM corta en {MAX_LEN} tokens: el resto no existe")
# <<<
