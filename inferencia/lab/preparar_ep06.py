"""Mediciones de ep06: el mismo Qwen2.5-0.5B con su KV cache GQA (2 heads de KV) contra una copia «MHA equivalente»
(14 heads de KV: cada head de K y V repetida 7 veces en los pesos; la cuenta da lo mismo, el cache es 7 veces más grande).
Decode con contexto de 4096 tokens y batch 1, 4 y 16, fp16 en MPS. Mediana de 10 pasos, dos rondas intercaladas.
Guarda lab/datos/ep06.json. Uso: .venv/bin/python -I preparar_ep06.py"""
import copy, json, os, statistics, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from transformers import AutoModelForCausalLM
from _modelo import cargar, sincronizar, bytes_kv, TEXTO_PPL

gqa, tok = cargar("0.5B", torch.float16)
dev = next(gqa.parameters()).device
cfg = copy.deepcopy(gqa.config)
cfg.num_key_value_heads = 14
mha = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16).to(dev).eval()
sd = gqa.state_dict()
for k, v in list(sd.items()):
    if "k_proj" in k or "v_proj" in k:          # (2·64, …) → (14·64, …): head j de KV para las queries 7j..7j+6
        sd[k] = v.unflatten(0, (2, 64)).repeat_interleave(7, 0).flatten(0, 1)
mha.load_state_dict(sd, strict=False)
mha.tie_weights()
L = 4096
base = tok(TEXTO_PPL * 40, return_tensors="pt").input_ids[:, :L].to(dev)


@torch.no_grad()
def medir(mod, B, pasos=12):
    x = base.repeat(B, 1)
    o = mod(x, use_cache=True, logits_to_keep=1)
    past, sig = o.past_key_values, o.logits[:, -1:].argmax(-1)
    kv = bytes_kv(past)
    toks, ts = [sig[0].item()], []
    for _ in range(pasos):
        sincronizar(dev); t0 = time.perf_counter()
        o = mod(sig, past_key_values=past, use_cache=True); sincronizar(dev)
        ts.append(time.perf_counter() - t0)
        past, sig = o.past_key_values, o.logits[:, -1:].argmax(-1)
        toks.append(sig[0].item())
    del past, o
    if str(dev) == "mps":
        torch.mps.empty_cache()
    return ts[2:], kv, toks


res = []
for B in [1, 4, 16]:
    t = {"GQA": [], "MHA": []}
    kvs, toks = {}, {}
    for ronda in range(2):
        for nombre, mod in [("GQA", gqa), ("MHA", mha)]:
            ts, kvs[nombre], toks[nombre] = medir(mod, B)
            t[nombre] += ts
    fila = {"B": B, "L": L, "iguales": toks["GQA"] == toks["MHA"]}
    for n in t:
        fila[n] = {"ms": statistics.median(t[n]) * 1000, "MiB_kv": kvs[n] / 2**20}
    res.append(fila)
    print(fila, flush=True)
pesos = sum(p.numel() * p.element_size() for p in gqa.parameters())
json.dump({"modelo": "Qwen2.5-0.5B-Instruct", "dtype": "float16", "dev": str(dev), "MiB_pesos": pesos / 2**20, "res": res},
          open(os.path.join(AQUI, "datos", "ep06.json"), "w"), indent=1)
