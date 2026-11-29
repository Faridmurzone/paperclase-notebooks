import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala_b as B

pares = B.leer("ep06_coseno.json")    # lab/preparar_ep06.py

# >>>
# mismo modelo, mismo learning rate, misma semilla, mismos batches:
#   largo: coseno de 40 M de bytes, mirado cuando lleva 10 M
#   corto: su propio coseno de 10 M (termina con lr al 10 %)
for p in pares:
    print(f"N={p['N']:>7,}  a los {p['tokens'] / 1e6:.0f} M de bytes:")
    print(f"   punto de la curva larga: {p['loss_largo']:.3f}")
    print(f"   corrida con coseno corto: {p['loss_corto']:.3f}")
# <<<
