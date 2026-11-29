import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

# >>>
cfg = E.cfg_barrido(n_layer=4, d_model=128, n_head=4)    # del barrido de la serie
r = E.corrida(cfg)                                       # ya entrenado: se lee
print(f"N = {r['N']:,}, {r['pasos']:,} pasos de {r['tokens_por_paso']:,} bytes")
for meta in (0, 10, 100, 1000, 4883):                   # checkpoints cercanos
    p = min(r["curva"], key=lambda q: abs(q["paso"] - meta))
    print(f"paso {p['paso']:>5}  {p['tokens'] / 1e6:>5.1f} M bytes  "
              f"val {p['loss_val']:.3f} nats = {p['bpb_val']:.2f} bits/byte")
print(f"{r['segundos']:.0f} s en la GPU de la Mac")
# <<<
