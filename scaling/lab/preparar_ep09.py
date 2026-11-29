"""ep09: predecir la loss de un modelo grande con los chicos, y medir la incertidumbre con bootstrap.

Pasos (todo con el protocolo del barrido principal: 40 M de bytes, coseno, lr_serie(N)):
  semillas  → entrena las semillas 1 y 2 de los 4 tamaños más chicos del barrido (con pesos).
  perdidas  → loss por ventana (1024 ventanas fijas de validación) de cada modelo con pesos: los 5 más chicos del
              barrido (con todas sus semillas) y los dos grandes (2,2 M y 4,7 M), si ya existen.
              → lab/datos/ep09_ventanas.npz
  predecir  → ajusta L(N) = E + A·N^(−α) con los 5 más chicos (semilla 0, 1024 ventanas) y 1000 réplicas bootstrap
              (cada réplica: una semilla al azar por tamaño y las ventanas re-muestreadas con reposición, las mismas
              para todos los tamaños). Predice para 2,2 M y 4,7 M. Guarda la predicción con fecha ANTES de mirar los
              grandes → lab/datos/ep09_prediccion.json (y la primera vez, también ep09_prediccion_previa.json)

Uso: cd lab && .venv/bin/python -I preparar_ep09.py [semillas] [perdidas] [predecir]"""
import datetime
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import _escala as E  # noqa: E402
import _escala_b as B  # noqa: E402

CHICOS = sorted(E.BARRIDO, key=lambda c: E.n_exacto(c["n_layer"], c["d_model"]))[:5]
GRANDES = sorted(E.BARRIDO, key=lambda c: E.n_exacto(c["n_layer"], c["d_model"]))[5:]
SEMILLAS = [0, 1, 2]
N_VENT = 1024


def con_semilla(cfg, s):
    return dict(cfg, semilla=s) if s else dict(cfg)


def perdidas_por_ventana(m, dev):
    _, va = E.cargar_splits()
    g = np.random.default_rng(1234)
    ini = g.integers(0, len(va) - E.N_CTX - 1, N_VENT)
    x = torch.from_numpy(np.stack([va[i:i + E.N_CTX] for i in ini]).astype(np.int64)).to(dev)
    y = torch.from_numpy(np.stack([va[i + 1:i + E.N_CTX + 1] for i in ini]).astype(np.int64)).to(dev)
    out = []
    with torch.no_grad():
        for k in range(0, N_VENT, 64):
            lg = m(x[k:k + 64])
            l = torch.nn.functional.cross_entropy(lg.reshape(-1, E.VOCAB), y[k:k + 64].reshape(-1), reduction="none")
            out.append(l.view(-1, E.N_CTX).mean(1).cpu().numpy())
    return np.concatenate(out)


def main(que):
    t0 = time.time()
    dev = E.dispositivo()
    if "semillas" in que:
        for cfg in CHICOS[:4]:
            for s in SEMILLAS[1:]:
                r = E.entrenar(con_semilla(cfg, s), verbose=False, guardar_pesos=True)
                print(f"N={r['N']:>9,} semilla={s} loss={r['loss_val']:.4f} ({r['segundos']} s; total {time.time() - t0:.0f} s)",
                      flush=True)
    if "perdidas" in que:
        datos = {}
        for cfg in CHICOS + GRANDES:
            for s in SEMILLAS:
                m = E.cargar_modelo(con_semilla(cfg, s), dev)
                if m is None:
                    continue
                N = E.contar_N(m)
                datos[f"N{N}_s{s}"] = perdidas_por_ventana(m, dev)
                print(f"N={N:>9,} semilla={s}: loss media {datos[f'N{N}_s{s}'].mean():.4f}", flush=True)
        np.savez(os.path.join(B.DATOS, "ep09_ventanas.npz"), **datos)
    if "predecir" in que:
        z = np.load(os.path.join(B.DATOS, "ep09_ventanas.npz"))
        Ns = [E.n_exacto(c["n_layer"], c["d_model"]) for c in CHICOS]
        objetivos = [E.n_exacto(c["n_layer"], c["d_model"]) for c in GRANDES]
        L0 = [z[f"N{N}_s0"].mean() for N in Ns]
        e, a, al = B.ajustar_potencia_E(Ns, L0)
        g = np.random.default_rng(0)
        preds = []
        for _ in range(1000):
            idx = g.integers(0, N_VENT, N_VENT)
            Lb = []
            for N in Ns:
                semillas = [s for s in SEMILLAS if f"N{N}_s{s}" in z.files]
                Lb.append(z[f"N{N}_s{g.choice(semillas)}"][idx].mean())
            eb, ab, alb = B.ajustar_potencia_E(Ns, Lb)
            preds.append([eb + ab * No ** -alb for No in objetivos] + [eb, alb])
        preds = np.array(preds)
        ya = [f"N{No}_s0" in z.files for No in objetivos]
        res = dict(fecha=datetime.datetime.now().isoformat(timespec="seconds"), ajuste_N=Ns, ajuste_L=[float(x) for x in L0],
                   E=e, A=a, alfa=al, objetivos=objetivos,
                   prediccion=[float(e + a * No ** -al) for No in objetivos],
                   p5=[float(x) for x in np.percentile(preds[:, :len(objetivos)], 5, axis=0)],
                   p95=[float(x) for x in np.percentile(preds[:, :len(objetivos)], 95, axis=0)],
                   alfa_p5=float(np.percentile(preds[:, -1], 5)), alfa_p95=float(np.percentile(preds[:, -1], 95)),
                   E_p5=float(np.percentile(preds[:, -2], 5)), E_p95=float(np.percentile(preds[:, -2], 95)),
                   objetivos_ya_evaluados_al_predecir=ya)
        if not os.path.exists(os.path.join(B.DATOS, "ep09_prediccion_previa.json")):
            B.guardar("ep09_prediccion_previa.json", res)   # la primera, antes de que existan los grandes
        B.guardar("ep09_prediccion.json", res)
        print(res, flush=True)
    print("EP09 TERMINADO", flush=True)


main(sys.argv[1:] or ["semillas", "perdidas", "predecir"])
