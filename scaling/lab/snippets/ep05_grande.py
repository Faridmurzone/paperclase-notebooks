import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E
import _cfg_ep04_05 as K

# >>>
chicos = {c["unicos"]: E.corrida_mezclada(c) for c in K.REPETIDOS}
print(" epochs   N=793 mil: final (mínimo)   N=2,2 M: final (mínimo)")
for cfg in K.REPETIDOS_GRANDE:                 # mismos datos, modelo 2,8x más grande
    g, c = E.corrida_mezclada(cfg), chicos[cfg["unicos"]]
    mg = min(p["loss_val"] for p in g["curva"])
    mc = min(p["loss_val"] for p in c["curva"])
    print(f"{cfg['tokens'] / cfg['unicos']:>6.0f}   {c['loss_val']:.3f} ({mc:.3f})"
          f"            {g['loss_val']:.3f} ({mg:.3f})")
# <<<
