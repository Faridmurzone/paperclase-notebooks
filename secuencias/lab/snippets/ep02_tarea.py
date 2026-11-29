"""ep02: la tarea de copiar, del módulo compartido _tareas.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# >>>
from _tareas import tarea_copiar

lote = tarea_copiar(n=2, largo=5, n_simbolos=8, seed=3)
print("vocab:", lote.vocab, " (0 = vacío, 1..8 = símbolos, 9 = SEP)")
for b in range(2):
    print("x   ", lote.x[b].tolist())
    print("y   ", lote.y[b].tolist())
    print("eval", lote.mascara[b].int().tolist())
# <<<
