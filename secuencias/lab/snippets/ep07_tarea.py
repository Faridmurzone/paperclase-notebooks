import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tareas import tarea_copia_selectiva
# >>>
lote = tarea_copia_selectiva(2, n_datos=4, largo=16, n_simbolos=8, seed=3)
dibujo = {0: ".", 9: "|"}                      # 0 = ruido, 9 = SEP
for x, y, m in zip(lote.x, lote.y, lote.mascara):
    print("entrada :", "".join(dibujo.get(int(t), str(int(t))) for t in x))
    print("objetivo:", " " * 16 + "".join(str(int(t)) for t in y[m]))
print("vocab:", lote.vocab, " largo T:", lote.x.shape[1])
# <<<
