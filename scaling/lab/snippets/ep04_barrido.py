import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

# >>>
corridas = E.barrido()           # 7 tamaños, 40 M de bytes cada uno (lab/preparar_barrido.py)
print("capas    d          N     lr    C (FLOPs)  final  mínimo")
for r in corridas:
    c, curva = r["cfg"], r["curva"]
    minimo = min(p["loss_val"] for p in curva)
    print(f"{c['n_layer']:>5} {c['d_model']:>4} {r['N']:>10,} {c['lr']:.4f} "
          f"{r['flops']:>10.1e}  {r['loss_val']:.3f}  {minimo:.3f}")
train, val = E.cargar_splits()
print(f"epochs: {corridas[0]['cfg']['tokens'] / len(train):.1f} "
      f"pasadas por el train; {sum(r['segundos'] for r in corridas) / 60:.0f} min en total")
# <<<
