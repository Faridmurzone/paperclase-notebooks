"""Mediciones de ep03 (memory-bound) en esta Mac. Guarda lab/datos/ep03.json.
La máquina se comparte con otros trabajos en la GPU: se toma el MÍNIMO de las repeticiones (el mejor caso)."""
import json, os, statistics, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, ids_chat, generar, bytes_pesos, n_parametros, sincronizar

PREGUNTA = "Explicá en tres frases cómo funciona un faro."
decode = []
for alias in ("0.5B", "1.5B"):
    for nombre, dt in (("float16", torch.float16), ("float32", torch.float32)):
        m, tok = cargar(alias, dt)
        ids = ids_chat(tok, PREGUNTA)
        generar(m, ids, 8)
        t = min(statistics.median(generar(m, ids, 48)[1]["t_pasos"]) for _ in range(7))
        decode.append({"modelo": alias, "dtype": nombre, "params": n_parametros(m), "bytes": bytes_pesos(m),
                       "t_decode_tok": t, "tok_s": 1 / t})
        print(decode[-1], flush=True)
        del m
        torch.mps.empty_cache()

# una matriz grande en float16: cuánto tarda multiplicarla por B vectores a la vez
dev = "mps"
W = torch.randn(16384, 8192, dtype=torch.float16, device=dev)
barrido = []
with torch.no_grad():
    for B in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        x = torch.randn(B, 8192, dtype=torch.float16, device=dev)
        for _ in range(10):
            y = x @ W.T
        sincronizar(dev)
        ts = []
        for _ in range(25):
            t0 = time.perf_counter(); y = x @ W.T; sincronizar(dev); ts.append(time.perf_counter() - t0)
        t = min(ts)
        bytes_ = W.numel() * 2 + x.numel() * 2 + y.numel() * 2
        flops = 2 * B * W.shape[0] * W.shape[1]
        barrido.append({"B": B, "t": t, "GBs": bytes_ / t / 1e9, "TFLOPs": flops / t / 1e12, "intensidad": flops / bytes_})
        print(barrido[-1], flush=True)
# control: con B = 1, ¿el tiempo crece con los bytes de la matriz? (si fuera overhead fijo, no crecería)
tamanos = []
with torch.no_grad():
    for filas in (2048, 4096, 8192, 16384, 32768):
        Wt = torch.randn(filas, 8192, dtype=torch.float16, device=dev)
        x = torch.randn(1, 8192, dtype=torch.float16, device=dev)
        for _ in range(3):
            y = x @ Wt.T
        sincronizar(dev)
        ts = []
        for _ in range(25):
            t0 = time.perf_counter(); y = x @ Wt.T; sincronizar(dev); ts.append(time.perf_counter() - t0)
        t = min(ts)
        tamanos.append({"filas": filas, "MB": Wt.numel() * 2 / 1e6, "t": t, "GBs": Wt.numel() * 2 / t / 1e9})
        print(tamanos[-1], flush=True)
        del Wt
json.dump({"pregunta": PREGUNTA, "decode": decode, "matmul": {"forma": [16384, 8192], "dtype": "float16", "barrido": barrido},
           "tamanos": tamanos},
          open(os.path.join(AQUI, "datos", "ep03.json"), "w"), indent=1)
