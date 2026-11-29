"""Mediciones de ep10: paso de decode de Qwen2.5-1.5B (fp16, MPS) según batch y largo del contexto.
Contexto 128, 1024 y 4096 tokens; batch 1, 8 y 32. Mediana de los pasos, dos rondas. Guarda lab/datos/ep10.json."""
import json, os, statistics, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, sincronizar, bytes_kv, TEXTO_PPL

m, tok = cargar("1.5B", torch.float16)
dev = next(m.parameters()).device
base = tok(TEXTO_PPL * 40, return_tensors="pt").input_ids.to(dev)
res = {}
with torch.no_grad():
    for ronda in range(2):
        for L in [128, 1024, 4096]:
            for B in [1, 8, 32]:
                x = base[:, :L].repeat(B, 1)
                o = m(x, use_cache=True, logits_to_keep=1)
                past, sig = o.past_key_values, o.logits[:, -1:].argmax(-1)
                kv = bytes_kv(past)
                ts = []
                for i in range(14):
                    sincronizar(dev); t0 = time.perf_counter()
                    o = m(sig, past_key_values=past, use_cache=True); sincronizar(dev)
                    if i >= 3:
                        ts.append(time.perf_counter() - t0)
                    past, sig = o.past_key_values, o.logits[:, -1:].argmax(-1)
                r = res.setdefault(f"{L}_{B}", {"L": L, "B": B, "MiB_kv": kv / 2**20, "pasos": []})
                r["pasos"] += ts
                del past, o
                torch.mps.empty_cache()
                print(L, B, statistics.median(ts) * 1000, flush=True)
filas = []
for r in res.values():
    ms = statistics.median(r["pasos"]) * 1000
    filas.append({"L": r["L"], "B": r["B"], "MiB_kv": r["MiB_kv"], "ms_paso": ms, "tok_s": r["B"] / ms * 1000})
pesos = sum(p.numel() * p.element_size() for p in m.parameters())
json.dump({"modelo": "Qwen2.5-1.5B-Instruct", "dtype": "float16", "dev": str(dev), "MiB_pesos": pesos / 2**20, "res": filas},
          open(os.path.join(AQUI, "datos", "ep10.json"), "w"), indent=1)
for f in filas:
    print(f)
