import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import (datos, exactos, recall, kmeans, niveles, construir_grafo,
                  buscar_hnsw, islas)
# >>>
for agrupados in [False, True]:
    X, Q = datos(agrupados=agrupados)   # True: 200 temas bien separados
    verdad = exactos(X, Q)
    C, asig = kmeans(X, 100)
    listas = [np.where(asig == j)[0] for j in range(100)]
    ivf = [listas[np.argmax(C @ q)] for q in Q]           # nprobe = 1
    ivf = [c[np.argsort(-(X[c] @ q))[:10]] for c, q in zip(ivf, Q)]
    nivel = niveles(len(X)); capas = construir_grafo(X, nivel)
    g = [buscar_hnsw(X, capas, int(np.argmax(nivel)), q, ef=40)[0] for q in Q]
    print(f"agrupados={agrupados!s:5}  IVF(1)={recall(ivf, verdad):.2f}  "
          f"grafo(40)={recall(g, verdad):.2f}  islas={islas(capas[0])}")
# <<<
