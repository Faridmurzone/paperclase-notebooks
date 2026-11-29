"""ep04: (1) la misma N con 5 formas distintas (ancho contra profundidad), receta del barrido principal;
(2) loss de cada modelo del barrido sobre TODO val.bin (evaluar_completo) → lab/datos/ep04_val_completo.json.
Uso: cd lab && nohup .venv/bin/python -I preparar_ep04.py > datos/ep04.log 2>&1 &"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets"))
import _escala as E
import _cfg_ep04_05 as K

t0 = time.time()
sal = []
for cfg in E.BARRIDO:
    m = E.cargar_modelo(cfg, dev=E.dispositivo())
    if m is None:
        print("falta", cfg, flush=True)
        continue
    L = E.evaluar_completo(m)
    sal.append(dict(cfg=cfg, N=E.contar_N(m), loss_val_completo=L))
    print(f"N={E.contar_N(m):>9,} val completo {L:.4f} nats ({time.time() - t0:.0f} s)", flush=True)
json.dump(sal, open(os.path.join(E.DATOS, "ep04_val_completo.json"), "w"), indent=1)
for cfg in K.CFG_EP04:
    r = E.entrenar(cfg, verbose=False)
    print(f"forma {cfg['n_layer']}x{cfg['d_model']} N={r['N']:,} final={r['loss_val']:.4f} {r['segundos']} s "
          f"(total {time.time() - t0:.0f} s)", flush=True)
print("EP04 TERMINADO", flush=True)
