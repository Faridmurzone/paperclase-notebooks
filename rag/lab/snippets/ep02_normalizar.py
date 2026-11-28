"""ep02 — con vectores de norma 1, producto punto, coseno y distancia ordenan igual."""
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 384)) * rng.uniform(0.5, 2.0, size=(1000, 1))
q = rng.normal(size=384)


def top5(s):
    return np.argsort(-s)[:5].tolist()


# >>>
def rankings(X, q):
    nX, nq = np.linalg.norm(X, axis=1), np.linalg.norm(q)
    return (top5(X @ q),                          # producto punto
            top5(X @ q / (nX * nq)),              # coseno
            top5(-np.linalg.norm(X - q, axis=1)))  # distancia


NOMBRES = ["dot ", "cos ", "dist"]
print("crudos")
for m, r in zip(NOMBRES, rankings(X, q)):
    print(" ", m, r)
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)    # cada fila / su largo
qn = q / np.linalg.norm(q)
print("norma 1")
for m, r in zip(NOMBRES, rankings(Xn, qn)):
    print(" ", m, r)
d2 = ((Xn - qn) ** 2).sum(1)
print(f"máx |d² − (2 − 2cos)| = {np.abs(d2 - (2 - 2 * Xn @ qn)).max():.1e}")
# <<<
