import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import datos, exactos, recall, kmeans

X, Q = datos()
verdad = exactos(X, Q)               # los 10 vecinos de verdad, por fuerza bruta
C, asig = kmeans(X, 100)
listas = [np.where(asig == j)[0] for j in range(100)]
# >>>
def buscar_ivf(q, nprobe, k=10):
    cerca = np.argsort(-(C @ q))[:nprobe]       # los nprobe centroides
    cand = np.concatenate([listas[j] for j in cerca])
    p = X[cand] @ q                              # solo esos documentos
    return cand[np.argsort(-p)[:k]], len(cand)

for nprobe in [1, 2, 4, 8, 16, 32]:
    res = [buscar_ivf(q, nprobe) for q in Q]
    r = recall([a for a, _ in res], verdad)
    mira = np.mean([n for _, n in res]) / len(X)
    print(f"nprobe={nprobe:2d}  recall@10={r:.2f}  mira {mira:5.1%}")
# <<<
