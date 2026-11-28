import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import datos

X, Q = datos()  # sintéticos: 20.000 vectores de 384 números, normalizados
# >>>
q = Q[0]                       # una consulta: 384 números
puntajes = X @ q               # un producto punto por documento
top = np.argpartition(-puntajes, 10)[:10]       # los 10 mejores, sin orden
top = top[np.argsort(-puntajes[top])]           # ordenados

print(f"documentos: {len(X):,}   dimensión: {X.shape[1]}")
print(f"multiplicaciones por consulta: {X.size:,}")
print(f"memoria del índice: {X.nbytes / 1e6:.1f} MB")
print(f"top 3: {top[:3]}  puntajes {np.round(puntajes[top[:3]], 3)}")
# <<<
