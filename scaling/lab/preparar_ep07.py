"""ep07: curvas IsoFLOP propias. Para cada presupuesto de compute C y cada tamaño N, D = C / (6·N) bytes, con su propio
schedule coseno del largo exacto (entrenar() arma el coseno sobre los pasos de ESA corrida), learning rate lr_serie(N)
(la misma regla que el barrido principal) y loss final evaluada en 1024 ventanas fijas de validación.

    lab/datos/ep07_isoflop.json  → [{C, n_layer, d_model, n_head, N, D, pasos, loss_val, bpb_val, segundos}]

Uso: cd lab && .venv/bin/python -I preparar_ep07.py [C ...]   (sin argumentos: todos los presupuestos de GRILLA)"""
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import _escala as E  # noqa: E402
import _escala_b as B  # noqa: E402

FAMILIA = {  # forma (n_layer, d_model, n_head) → N sin embeddings
    "x": (1, 16, 2), "z": (2, 16, 2), "y": (2, 24, 2), "a": (2, 32, 2), "b": (2, 48, 3), "c": (3, 48, 3), "d": (3, 64, 4), "e": (4, 80, 4),
    "f": (4, 112, 4), "g": (4, 128, 4), "h": (5, 144, 4), "i": (6, 176, 4), "j": (6, 224, 7),
}
GRILLA = {1e12: "xzyabc", 3e12: "zyabcd", 1e13: "yabcde", 3e13: "abcdef"}


def cfg_iso(C, forma):
    L, d, h = forma
    N = E.n_exacto(L, d)
    return dict(n_layer=L, d_model=d, n_head=h, tokens=int(round(C / (6 * N))),
                lr=round(E.lr_serie(N), 6), evals=8, eval_secs=1024)


def main(presupuestos):
    t0 = time.time()
    previos = {(r["C"], r["n_layer"], r["d_model"]): r for r in (B.leer("ep07_isoflop.json")
                                                                 if os.path.exists(os.path.join(B.DATOS, "ep07_isoflop.json")) else [])}
    for C in presupuestos:
        for k in GRILLA[C]:
            cfg = cfg_iso(C, FAMILIA[k])
            r = E.entrenar(cfg, verbose=False)
            fila = dict(C=C, n_layer=cfg["n_layer"], d_model=cfg["d_model"], n_head=cfg["n_head"], N=r["N"],
                        D=r["pasos"] * r["tokens_por_paso"], pasos=r["pasos"], lr=cfg["lr"],
                        loss_val=r["loss_val"], bpb_val=r["bpb_val"], segundos=r["segundos"])
            previos[(C, cfg["n_layer"], cfg["d_model"])] = fila
            print(f"C={C:.0e} N={r['N']:>9,} D={fila['D']:>12,} pasos={r['pasos']:>6} lr={cfg['lr']:.4f} "
                  f"loss={r['loss_val']:.4f} ({r['segundos']} s; total {time.time() - t0:.0f} s)", flush=True)
            B.guardar("ep07_isoflop.json", sorted(previos.values(), key=lambda f: (f["C"], f["N"])))
    print("EP07 TERMINADO", flush=True)


main([float(x) for x in sys.argv[1:]] or sorted(GRILLA))
