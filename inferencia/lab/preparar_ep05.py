"""Mediciones de ep05: Qwen 0.5B con las capas lineales cuantizadas a mano. Guarda lab/datos/ep05.json.
Velocidad: mediana de los pasos de decode, MÍNIMO de 5 corridas (la GPU se comparte con otros trabajos)."""
import json, os, statistics, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, ids_chat, generar, perplexity
from _cuant import cuantizar_modelo, bytes_modelo

PREGUNTA = "Explicá en tres frases cómo funciona un faro."
CONFIGS = [("float16", None, None, True), ("int8 por fila", 8, None, True), ("int4 por fila", 4, None, True),
           ("int4 g128", 4, 128, True), ("int4 g32", 4, 32, True), ("int4 g32 asim", 4, 32, False),
           ("int3 g32 (en 4 bits)", 3, 32, True)]
res = []
for nombre, bits, grupo, sim in CONFIGS:
    m, tok = cargar("0.5B", torch.float16)
    n = cuantizar_modelo(m, bits, grupo, sim) if bits else 0
    ppl = perplexity(m, tok)
    ids = ids_chat(tok, PREGUNTA)
    generar(m, ids, 8)
    corridas = [generar(m, ids, 48) for _ in range(5)]
    t = min(statistics.median(c[1]["t_pasos"]) for c in corridas)
    r = {"tok_s": 1 / t, "t_decode_tok": t, "ids": corridas[0][0]}
    res.append({"config": nombre, "bits": bits, "grupo": grupo, "simetrico": sim, "capas": n, "ppl": ppl,
                "bytes": bytes_modelo(m), "tok_s": r["tok_s"], "t_decode_tok": r["t_decode_tok"],
                "respuesta": tok.decode(r["ids"][:40])})
    print({k: v for k, v in res[-1].items() if k != "respuesta"}, flush=True)
    del m
    torch.mps.empty_cache()
json.dump({"pregunta": PREGUNTA, "configs": res}, open(os.path.join(AQUI, "datos", "ep05.json"), "w"), indent=1, ensure_ascii=False)
