import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tareas import tarea_recall
# >>>
lote = tarea_recall(1, n_pares=4, n_consultas=3,
                    n_claves=8, n_valores=8, seed=5)
nombre = lambda t: f"k{t}" if t <= 8 else f"v{t - 8}"   # claves 1..8
x, y, m = lote.x[0].tolist(), lote.y[0].tolist(), lote.mascara[0].tolist()
pares = [f"{nombre(x[i])}→{nombre(x[i + 1])}" for i in range(0, 8, 2)]
print("pares   :", " ".join(pares))
print("consulta:", " ".join(nombre(t) for t in x[8:]))
print("objetivo:", " ".join(nombre(t) for t, b in zip(y, m) if b))
# <<<
