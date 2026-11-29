import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E
import _cfg_ep04_05 as K

# >>>
# la misma N (~790 mil) repartida de 5 formas: pocas capas anchas o muchas finitas
print("capas    d   d/capas        N   loss final   segundos")
for cfg in K.CFG_EP04:                        # lab/preparar_ep04.py
    r = E.corrida(cfg)
    L, d = cfg["n_layer"], cfg["d_model"]
    print(f"{L:>5} {d:>4} {d / L:>9.0f} {r['N']:>9,}   {r['loss_val']:.3f}"
          f"        {r['segundos']:.0f}")
# <<<
