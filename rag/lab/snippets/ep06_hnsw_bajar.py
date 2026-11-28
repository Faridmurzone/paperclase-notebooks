import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _ann import datos, niveles, construir_grafo

X, Q = datos()
nivel = niveles(len(X))
capas = construir_grafo(X, nivel)  # capas[l][nodo] = vecinos de ese nodo en la capa l
entrada = int(np.argmax(nivel))    # un nodo del piso más alto
q = Q[0]
# >>>
actual = entrada
for l in range(len(capas) - 1, 0, -1):     # de arriba hacia abajo
    pasos = 0
    while True:                             # greedy dentro de la capa
        v = capas[l][actual]                # vecinos del nodo actual
        s = X[v] @ q
        if s.max() <= X[actual] @ q:        # ninguno está más cerca:
            break                           # bajamos de piso
        actual, pasos = int(v[s.argmax()]), pasos + 1
    print(f"capa {l}: {pasos} saltos, similitud {X[actual] @ q:.3f}")
print(f"mejor posible:          {np.max(X @ q):.3f}")
# <<<
