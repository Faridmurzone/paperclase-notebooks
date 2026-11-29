"""Mediciones de ep02 (con y sin KV cache) en esta Mac. Guarda lab/datos/ep02.json.
La máquina se comparte con otros trabajos en la GPU: por paso se toma el MÍNIMO de 5 corridas (el mejor caso)."""
import json, os, statistics, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, ids_chat, generar, TEXTO_PPL

m, tok = cargar("0.5B", torch.float16)
dev = next(m.parameters()).device
PROMPT = "Resumí este texto en dos frases:\n\n" + TEXTO_PPL
ids = ids_chat(tok, PROMPT)
N = 300
res = {}
for cache in (True, False):
    generar(m, ids, 4, cache=cache)
    pasos, pres, tots, nuevos = [], [], [], None
    for _ in range(5):
        nuevos, info = generar(m, ids, N, cache=cache)
        pasos.append(info["t_pasos"]); pres.append(info["t_prefill"]); tots.append(info["t_prefill"] + sum(info["t_pasos"]))
    por_paso = [min(p[i] for p in pasos) for i in range(N - 1)]
    res["con" if cache else "sin"] = {"ids": nuevos, "t_prefill": min(pres), "t_total": min(pres) + sum(por_paso),
                                      "t_pasos": por_paso}
    print(cache, res["con" if cache else "sin"]["t_total"], flush=True)
out = {"modelo": "Qwen2.5-0.5B-Instruct", "dtype": "float16", "T_prompt": ids.shape[1], "n": N,
       "iguales": res["con"]["ids"] == res["sin"]["ids"], "respuesta": tok.decode(res["con"]["ids"]), **res}
json.dump(out, open(os.path.join(AQUI, "datos", "ep02.json"), "w"), indent=1, ensure_ascii=False)
print(out["T_prompt"], out["iguales"], res["con"]["t_total"], res["sin"]["t_total"])
