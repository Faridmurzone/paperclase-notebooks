import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

# >>>
modelo = E.cargar_modelo(E.cfg_barrido(4, 128, 4))      # el de 793 mil, entrenado
texto = b"def area(radio):\n    return 3.14159 * radio ** 2\n"
x = torch.tensor(list(texto))[None]
with torch.no_grad():
    logp = modelo(x[:, :-1]).log_softmax(-1)[0]          # log p de cada byte
bits = -logp[torch.arange(len(texto) - 1), x[0, 1:]] / math.log(2)
tramo = list(range(texto.index(b"return") - 1, len(texto) - 2))  # 2ª línea
items = [f"{chr(texto[i + 1])!r}:{bits[i]:.1f}" for i in tramo]
for k in range(0, len(items), 7):
    print("  ".join(items[k:k + 7]))
print(f"promedio del tramo: {bits[tramo].mean():.2f} bits/byte")
# <<<
