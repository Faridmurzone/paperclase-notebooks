"""Mediciones de ep01 (prefill y decode) en esta Mac. Guarda lab/datos/ep01.json. Uso: .venv/bin/python -I preparar_ep01.py"""
import json, os, statistics, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, ids_chat, mediana_generar, sincronizar, TEXTO_PPL

m, tok = cargar("0.5B", torch.float16)
dev = next(m.parameters()).device
PREGUNTA = "Explicá en tres frases cómo funciona un faro."
ids = ids_chat(tok, PREGUNTA)
r = mediana_generar(m, ids, 64, cache=True, reps=5)
out = {"modelo": "Qwen2.5-0.5B-Instruct", "dtype": "float16", "dev": str(dev), "pregunta": PREGUNTA,
       "T_prompt": ids.shape[1], "n": 64, "t_prefill": r["t_prefill"], "t_decode_tok": r["t_decode_tok"],
       "tok_s": r["tok_s"], "t_total": r["t_total"], "respuesta": tok.decode(r["ids"])}

base = tok(TEXTO_PPL * 12, return_tensors="pt").input_ids.to(dev)
barrido = []
with torch.no_grad():
    for T in [16, 64, 256, 1024, 2048]:
        x = base[:, :T]
        m(x, use_cache=True); sincronizar(dev)  # calentamiento
        pre, dec = [], []
        for _ in range(5):
            sincronizar(dev); t0 = time.perf_counter()
            o = m(x, use_cache=True); sincronizar(dev)
            pre.append(time.perf_counter() - t0)
            past, sig = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
            for _ in range(8):
                t0 = time.perf_counter()
                o = m(sig, past_key_values=past, use_cache=True); sincronizar(dev)
                dec.append(time.perf_counter() - t0)
                past, sig = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        barrido.append({"T": T, "t_prefill": statistics.median(pre), "t_decode": statistics.median(dec)})
        print(barrido[-1], flush=True)
out["barrido"] = barrido
json.dump(out, open(os.path.join(AQUI, "datos", "ep01.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "barrido"}, ensure_ascii=False, indent=1))
