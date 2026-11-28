import sys, os, heapq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import datos, exactos, recall, niveles, construir_grafo, bajar

X, Q = datos()
verdad = exactos(X, Q)
nivel = niveles(len(X))
capas = construir_grafo(X, nivel)
entrada = int(np.argmax(nivel))
# >>>
def buscar_hnsw(q, ef, k=10):
    i, n = bajar(X, capas, entrada, q)       # llegada a la capa 0
    cand, res, visto = [(-(X[i] @ q), i)], [(X[i] @ q, i)], {i}
    while cand:                               # beam de ancho ef
        s, i = heapq.heappop(cand)            # el candidato más parecido
        if -s < res[0][0] and len(res) >= ef:
            break                             # ya no puede mejorar
        nuevos = [j for j in capas[0][i] if j not in visto]
        visto.update(nuevos); n += len(nuevos)
        for j, sj in zip(nuevos, X[nuevos] @ q):
            if len(res) < ef or sj > res[0][0]:
                heapq.heappush(cand, (-sj, j)); heapq.heappush(res, (sj, j))
                if len(res) > ef: heapq.heappop(res)    # sale el peor
    return [j for _, j in heapq.nlargest(k, res)], n

for ef in [10, 20, 40, 80, 160]:
    out = [buscar_hnsw(q, ef) for q in Q]
    r = recall([a for a, _ in out], verdad)
    print(f"ef={ef:3d}  recall@10={r:.3f}  mira {np.mean([n for _, n in out]) / len(X):5.1%}")
# <<<
