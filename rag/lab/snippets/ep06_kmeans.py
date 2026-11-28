import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import datos

X, Q = datos()
# >>>
def kmeans(X, c, iters=10):
    rng = np.random.default_rng(0)
    C = X[rng.choice(len(X), c, replace=False)]  # c puntos al azar
    for _ in range(iters):
        asig = np.argmax(X @ C.T, axis=1)  # centroide más parecido
        for j in range(c):
            m = X[asig == j].mean(0)        # promedio de su grupo
            C[j] = m / np.linalg.norm(m)
    return C, np.argmax(X @ C.T, axis=1)

C, asig = kmeans(X, c=100)
listas = [np.where(asig == j)[0] for j in range(100)]  # listas invertidas
tam = [len(l) for l in listas]
print(f"centroides: {C.shape}")
print(f"tamaño de las listas: mín {min(tam)}, media {np.mean(tam):.0f}, máx {max(tam)}")
# <<<
