"""Barrido principal de la serie: los 7 tamaños de E.BARRIDO (≈6,6 mil a ≈4,7 millones de parámetros sin embeddings),
cada uno con 40 M de bytes de entrenamiento, curva de validación completa (60 checkpoints) y pesos guardados.
Cachea cada corrida en lab/datos/corridas/: si se corta, se relanza y sigue desde la que falta.
Uso: cd lab && nohup .venv/bin/python -I preparar_barrido.py > datos/barrido.log 2>&1 &"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets"))
import _escala as E

t0 = time.time()
for cfg in sorted(E.BARRIDO, key=lambda c: E.n_exacto(c["n_layer"], c["d_model"])):
    print(f"== {cfg}", flush=True)
    r = E.entrenar(cfg, verbose=True, guardar_pesos=True)
    print(f"== N={r['N']:,} loss_val={r['loss_val']:.4f} nats ({r['bpb_val']:.3f} bpb) en {r['segundos']} s; "
          f"total {time.time() - t0:.0f} s", flush=True)
print("BARRIDO TERMINADO", flush=True)
