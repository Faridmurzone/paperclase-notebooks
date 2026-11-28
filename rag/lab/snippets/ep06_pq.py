import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import datos, exactos, recall

X, Q = datos()
verdad = exactos(X, Q)


def cercano(Y, C):  # índice del centroide más cercano (distancia euclídea)
    return np.argmin((C ** 2).sum(1)[None] - 2 * Y @ C.T, axis=1)


def kmeans_l2(Y, c=256, iters=8):
    rng = np.random.default_rng(0)
    C = Y[rng.choice(len(Y), c, replace=False)].copy()
    for _ in range(iters):
        a = cercano(Y, C)
        for j in range(c):
            if np.any(a == j):
                C[j] = Y[a == j].mean(0)
    return C
# >>>
m = 48                                   # 384 = 48 pedazos de 8
partes = X.reshape(len(X), m, 8)
libros = [kmeans_l2(partes[:, s]) for s in range(m)]   # 256 centroides c/u
codigos = np.stack([cercano(partes[:, s], libros[s])     # 48 bytes
                    for s in range(m)], axis=1).astype(np.uint8)

def buscar_pq(q, k=10):
    tabla = np.stack([libros[s] @ q[8*s:8*s+8] for s in range(m)])  # 48×256
    puntaje = tabla[np.arange(m), codigos].sum(1)   # 48 sumas por documento
    return np.argsort(-puntaje)[:k]

print(f"bytes: {X[0].nbytes} → {codigos[0].nbytes}")
print(f"recall@10 = {recall([buscar_pq(q) for q in Q], verdad):.2f}")
# <<<
