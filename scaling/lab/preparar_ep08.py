"""ep08: dos barridos chicos de hiperparámetros.

    lr     → lab/datos/ep08_lr.json: 4 anchos (d_model 32, 64, 128, 256, siempre 4 capas, head de 32 dimensiones o
             menos) × 6 learning rates (de 0,5·10⁻³ a 16·10⁻³, cada uno el doble del anterior), 5 M de bytes con coseno.
    batch  → lab/datos/ep08_batch.json: un modelo fijo (3 capas, d = 64, N ≈ 150 mil) con batch de 8 a 256 secuencias
             de 128 bytes, learning rate CONSTANTE después del warmup (lr_min_frac = 1) escalado como √(batch/64),
             20 M de bytes por corrida y 60 checkpoints: de cada curva sale cuántos pasos hacen falta para llegar a
             una loss objetivo.

Uso: cd lab && .venv/bin/python -I preparar_ep08.py [lr] [batch]   (sin argumentos: los dos)"""
import math
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import _escala as E  # noqa: E402
import _escala_b as B  # noqa: E402

ANCHOS = [32, 64, 128, 256]
LRS = [0.5e-3, 1e-3, 2e-3, 4e-3, 8e-3, 16e-3]
BATCHES = [8, 16, 32, 64, 128, 256]
LR_BATCH_64 = 3e-3


def cfg_lr(d, lr):
    return dict(n_layer=4, d_model=d, n_head=max(1, d // 32), tokens=5_000_000, lr=lr, evals=4, eval_secs=1024)


def cfg_batch(b):
    return dict(n_layer=3, d_model=64, n_head=4, tokens=20_000_000, batch=b,
                lr=round(LR_BATCH_64 * math.sqrt(b / 64), 6), lr_min_frac=1.0, evals=60)


def main(que):
    t0 = time.time()
    if "lr" in que:
        filas = []
        for d in ANCHOS:
            for lr in LRS:
                r = E.entrenar(cfg_lr(d, lr), verbose=False)
                filas.append(dict(d_model=d, N=r["N"], lr=lr, loss_val=r["loss_val"], segundos=r["segundos"]))
                print(f"d={d:>3} N={r['N']:>9,} lr={lr:.4f} loss={r['loss_val']:.4f} ({r['segundos']} s; "
                      f"total {time.time() - t0:.0f} s)", flush=True)
                B.guardar("ep08_lr.json", filas)
    if "batch" in que:
        filas = []
        for b in BATCHES:
            r = E.entrenar(cfg_batch(b), verbose=False)
            filas.append(dict(batch=b, lr=cfg_batch(b)["lr"], N=r["N"], tokens_por_paso=r["tokens_por_paso"],
                              curva=[dict(paso=p["paso"], tokens=p["tokens"], loss_val=p["loss_val"]) for p in r["curva"]],
                              segundos=r["segundos"]))
            print(f"batch={b:>3} lr={cfg_batch(b)['lr']:.5f} loss final={r['loss_val']:.4f} ({r['segundos']} s; "
                  f"total {time.time() - t0:.0f} s)", flush=True)
            B.guardar("ep08_batch.json", filas)
    print("EP08 TERMINADO", flush=True)


main(sys.argv[1:] or ["lr", "batch"])
