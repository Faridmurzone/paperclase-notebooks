"""Mediciones de ep08 (y ep10): decode con batch de distinto tamaño, Qwen2.5 0.5B y 1.5B, fp16 en MPS.
Cada secuencia del batch tiene un prompt de 128 tokens; se mide el tiempo de cada paso de decode (un token nuevo
para TODAS las secuencias). También el prefill. Dos rondas, mediana. Guarda lab/datos/ep08.json."""
import json, os, statistics, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, sincronizar, TEXTO_PPL

T, PASOS = 128, 20
BS = [1, 2, 4, 8, 16, 32, 64, 128]
res = {}
for alias in ["0.5B", "1.5B"]:
    m, tok = cargar(alias, torch.float16)
    dev = next(m.parameters()).device
    base = tok(TEXTO_PPL, return_tensors="pt").input_ids[:, :T].to(dev)
    filas = {B: {"paso": [], "prefill": []} for B in BS}
    with torch.no_grad():
        for ronda in range(2):
            for B in BS:
                x = base.repeat(B, 1)
                sincronizar(dev); t0 = time.perf_counter()
                o = m(x, use_cache=True, logits_to_keep=1); sincronizar(dev)
                filas[B]["prefill"].append(time.perf_counter() - t0)
                past, sig = o.past_key_values, o.logits[:, -1:].argmax(-1)
                for i in range(PASOS):
                    sincronizar(dev); t0 = time.perf_counter()
                    o = m(sig, past_key_values=past, use_cache=True); sincronizar(dev)
                    if i >= 3:
                        filas[B]["paso"].append(time.perf_counter() - t0)
                    past, sig = o.past_key_values, o.logits[:, -1:].argmax(-1)
                del past, o
                torch.mps.empty_cache()
    res[alias] = []
    for B in BS:
        paso = statistics.median(filas[B]["paso"])
        pre = statistics.median(filas[B]["prefill"][1:] or filas[B]["prefill"])
        res[alias].append({"B": B, "ms_paso": paso * 1000, "tok_s": B / paso, "ms_prefill": pre * 1000,
                           "tok_s_prefill": B * T / pre})
        print(alias, res[alias][-1], flush=True)
    del m
    torch.mps.empty_cache()
json.dump({"dtype": "float16", "dev": "mps", "T_prompt": T, "res": res},
          open(os.path.join(AQUI, "datos", "ep08.json"), "w"), indent=1)
