import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E
import _cfg_ep04_05 as K

# >>>
base = E.corrida_mezclada(K.REPETIDOS[0])["loss_val"]   # 1 epoch: todo nuevo
print("epochs  loss   vs 1 epoch   D'/D según Muennighoff")
for cfg in K.REPETIDOS[1:6]:
    U, D = cfg["unicos"], cfg["tokens"]
    R = D / U - 1                                        # repeticiones
    L = E.corrida_mezclada(cfg)["loss_val"]
    D_ef = U + U * 15.4 * (1 - math.exp(-R / 15.4))      # datos "efectivos"
    print(f"{R + 1:>5.0f}  {L:.3f}  {(L / base - 1) * 100:>+8.1f} %   {D_ef / D:>10.0%}")
# <<<
