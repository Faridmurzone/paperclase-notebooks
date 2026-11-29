import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

tr, va = E.cargar_splits()
tr, va = tr.astype(np.int64), va.astype(np.int64)
# >>>
def contexto(d, n):                    # los n-1 bytes previos, como un entero
    c = np.zeros(len(d) - n + 1, dtype=np.int64)
    for i in range(n - 1):
        c = c * 256 + d[i:len(d) - n + 1 + i]
    return c

def loss_conteo(n, k=0.1):             # modelo de n-gramas por bytes
    cuentas = np.zeros((256 ** (n - 1), 256))
    np.add.at(cuentas, (contexto(tr, n), tr[n - 1:]), 1)   # contar en train
    p = (cuentas + k) / (cuentas + k).sum(1, keepdims=True)  # +k: nada es 0
    return -np.log(p[contexto(va, n), va[n - 1:]]).mean()    # nats en val

print(f"al azar: {math.log(256):.3f} nats = 8.000 bits/byte")
for n, nombre in [(1, "unigrama"), (2, "bigrama"), (3, "trigrama")]:
    L = loss_conteo(n)
    print(f"{nombre}: {L:.3f} nats = {L / math.log(2):.3f} bits/byte")
# <<<
