import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala as E

# >>>
corridas = E.barrido()            # 7 tamaños, 40 M de bytes cada uno
for r in corridas:
    final = r["curva"][-1]
    N, D = r["N"], final["tokens"]
    C = 6 * N * D                 # FLOPs: 6 por parámetro y por byte
    print(f"N={N:>9,}  D={D / 1e6:4.0f} M  C={C:.1e}"
          f"  loss={final['loss_val']:.3f}")
# <<<
