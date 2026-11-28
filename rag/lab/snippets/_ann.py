"""Datos y piezas compartidas de ep06 (búsqueda aproximada). Dueño: ep06–10 (rag-b).
Vectores SINTÉTICOS: 20.000 puntos en 384 dimensiones que en realidad varían sobre todo en 16 direcciones
(los embeddings reales tampoco llenan todo el espacio), más un poco de ruido, normalizados. Nada de datos reales."""
import numpy as np

N, D, INTRINSECA, TEMAS, K = 20_000, 384, 16, 200, 10


def datos(semilla=0, n=N, nq=200, agrupados=False):
    """agrupados=True: 200 temas separados (cada punto = centro de su tema + ruido)."""
    rng = np.random.default_rng(semilla)
    A = rng.normal(size=(TEMAS if agrupados else INTRINSECA, D))
    def nube(m):
        if agrupados:
            x = A[rng.integers(0, TEMAS, m)] + 0.9 * rng.normal(size=(m, D))
        else:
            x = rng.normal(size=(m, INTRINSECA)) @ A + 0.3 * rng.normal(size=(m, D))
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    return nube(n), nube(nq)


def exactos(X, Q, k=K):
    S = Q @ X.T
    top = np.argpartition(-S, k, axis=1)[:, :k]
    return top


def recall(encontrados, verdad):
    return float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(encontrados, verdad)]))


def kmeans(X, c, iters=10, semilla=0):
    rng = np.random.default_rng(semilla)
    C = X[rng.choice(len(X), c, replace=False)]
    for _ in range(iters):
        asig = np.argmax(X @ C.T, axis=1)
        for j in range(c):
            miembros = X[asig == j]
            if len(miembros):
                m = miembros.mean(0)
                C[j] = m / np.linalg.norm(m)
    asig = np.argmax(X @ C.T, axis=1)
    return C, asig


def niveles(n, M=16, semilla=0):
    rng = np.random.default_rng(semilla)
    return np.floor(-np.log(rng.random(n)) / np.log(M)).astype(int)


def construir_grafo(X, nivel, M=16):
    """Atajo de juguete: en cada capa, los M vecinos exactos (2M en la capa 0) + aristas de vuelta.
    El HNSW real inserta punto por punto usando su propia búsqueda; el grafo que sale se parece."""
    capas = []
    for l in range(nivel.max() + 1):
        idx = np.where(nivel >= l)[0]
        m = min(2 * M if l == 0 else M, len(idx) - 1)
        vec = {int(i): set() for i in idx}
        Y = X[idx]
        for a in range(0, len(idx), 2048):
            S = Y[a:a + 2048] @ Y.T
            S[np.arange(S.shape[0]), a + np.arange(S.shape[0])] = -np.inf
            top = np.argpartition(-S, m, axis=1)[:, :m]
            for f, fila in enumerate(top):
                i = int(idx[a + f])
                for j in idx[fila]:
                    vec[i].add(int(j)); vec[int(j)].add(i)
        capas.append({i: np.fromiter(v, dtype=np.int64) for i, v in vec.items()})
    return capas


def bajar(X, capas, entrada, q):
    """Greedy por las capas de arriba (copia de ep06_hnsw_bajar). Devuelve el nodo de llegada y cuántos comparó."""
    actual, n = entrada, 0
    for l in range(len(capas) - 1, 0, -1):
        while True:
            v = capas[l][actual]
            s = X[v] @ q
            n += len(v)
            if s.max() <= X[actual] @ q:
                break
            actual = int(v[s.argmax()])
    return actual, n


def buscar_hnsw(X, capas, entrada, q, ef, k=10):
    """Copia de la búsqueda de ep06_hnsw, para reusarla en otros snippets."""
    import heapq
    i, n = bajar(X, capas, entrada, q)
    cand, res, visto = [(-(X[i] @ q), i)], [(X[i] @ q, i)], {i}
    while cand:
        s, i = heapq.heappop(cand)
        if -s < res[0][0] and len(res) >= ef:
            break
        nuevos = [j for j in capas[0][i] if j not in visto]
        visto.update(nuevos); n += len(nuevos)
        for j, sj in zip(nuevos, X[nuevos] @ q):
            if len(res) < ef or sj > res[0][0]:
                heapq.heappush(cand, (-sj, j)); heapq.heappush(res, (sj, j))
                if len(res) > ef:
                    heapq.heappop(res)
    return [j for _, j in heapq.nlargest(k, res)], n


def islas(grafo):
    """Cantidad de componentes conexas de un grafo {nodo: vecinos}."""
    visto, comp = set(), 0
    for a in grafo:
        if a in visto:
            continue
        comp += 1
        pila = [a]; visto.add(a)
        while pila:
            for j in grafo[pila.pop()]:
                j = int(j)
                if j not in visto:
                    visto.add(j); pila.append(j)
    return comp
