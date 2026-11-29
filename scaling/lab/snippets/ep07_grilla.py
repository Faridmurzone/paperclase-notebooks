import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

formas = [(2, 24, 2), (2, 32, 2), (2, 48, 3), (3, 48, 3), (3, 64, 4), (4, 80, 4)]

# >>>
C = 1e13                                    # presupuesto fijo de FLOPs
for capas, d, heads in formas:
    N = E.n_exacto(capas, d)                # parámetros sin embeddings
    D = C / (6 * N)                         # C = 6·N·D  →  D = C / 6N
    pasos = round(D / (64 * 128))           # batch de 64 × 128 bytes
    cfg = dict(n_layer=capas, d_model=d, n_head=heads,
               tokens=int(D), lr=E.lr_serie(N))
    # E.entrenar(cfg) arma su coseno sobre esos pasos exactos
    print(f"N={N:>7,}  D={D / 1e6:6.1f} M  pasos={pasos:>6,}"
          f"  D/N={D / N:6.0f}")
# <<<
