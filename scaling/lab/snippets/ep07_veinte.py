import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer
from transformers.utils import logging

import _escala as E
import _escala_b as B

logging.set_verbosity_error()
_, val = E.cargar_splits()
filas = B.leer("ep07_isoflop.json")
nuestro = {C: round(C / (6 * B.optimo_isoflop(filas, C) ** 2)) for C in (1e12, 3e13)}  # D/N en el óptimo

# >>>
print(f"Chinchilla: {1.4e12 / 70e9:.0f} tokens por parámetro")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
texto = val[:200_000].tobytes().decode("utf-8", "ignore")
bytes_por_token = len(texto.encode()) / len(tok(texto)["input_ids"])
print(f"un token de Qwen ≈ {bytes_por_token:.1f} bytes de este código")
for C, bytes_por_param in nuestro.items():
    print(f"C={C:.0e}: {bytes_por_param} bytes/parám ≈ "
          f"{bytes_por_param / bytes_por_token:.0f} tokens/parám")
# <<<
