"""ep05: L(D) con datos frescos y el efecto de repetir epochs (modelo fijo). Corridas cacheadas por _escala.
Uso: cd lab && nohup .venv/bin/python -I preparar_ep05.py > datos/ep05.log 2>&1 &"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets"))
import _escala as E
import _cfg_ep04_05 as K

t0 = time.time()
# entrenar_mezclado: los U bytes únicos salen de archivos al azar (con entrenar() serían los primeros U bytes del
# train en orden alfabético: pocos paquetes, distintos de val). Las corridas viejas sin mezclar quedan en el caché.
for cfg in K.REPETIDOS + K.REPETIDOS_GRANDE:
    r = E.entrenar_mezclado(cfg, verbose=False)
    mejor = min(p["loss_val"] for p in r["curva"])
    print(f"tokens={cfg['tokens']:>10,} unicos={cfg['unicos']:>10,} N={r['N']:>9,} final={r['loss_val']:.4f} "
          f"mejor={mejor:.4f} {r['segundos']} s (total {time.time() - t0:.0f} s)", flush=True)
print("EP05 TERMINADO", flush=True)
