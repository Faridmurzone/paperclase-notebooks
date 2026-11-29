"""ep10 — Mamba 130M contra Pythia 160M (mismos datos: the Pile; mismo tokenizer GPT-NeoX), en CPU de esta Mac.
Mide: (1) bytes del cache y ms por token generado según el largo del contexto, (2) perplexity sobre código de la biblioteca
estándar de Python, (3) recall de un número puesto lejos en el contexto. Mediana de repeticiones.
Guarda lab/datos/ep10_medidas.json. Uso: HF_HUB_OFFLINE=1 .venv/bin/python -I preparar_ep10.py  (~10 min)
Ojo: Mamba corre la implementación de referencia en PyTorch de transformers (sin kernels CUDA): es más lenta que la oficial."""
import json
import math
import os
import random
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

AQUI = os.path.dirname(os.path.abspath(__file__))
STDLIB = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13"
ARCHIVOS = ["textwrap.py", "heapq.py", "bisect.py", "fractions.py", "statistics.py", "json/decoder.py", "json/encoder.py",
            "string.py", "calendar.py", "colorsys.py", "difflib.py", "shlex.py", "graphlib.py", "queue.py"]
MODELOS = {"Mamba 130M": "state-spaces/mamba-130m-hf", "Pythia 160M": "EleutherAI/pythia-160m"}
torch.set_num_threads(1)   # 1 hilo: con más, el conv1d de la implementación de referencia de Mamba se traba en CPU
torch.set_grad_enabled(False)


def bytes_cache(cache):
    """Suma los bytes de todos los tensores que guarda el cache (keys/values en Pythia, estados en Mamba)."""
    vistos, total = set(), 0

    def walk(v):
        nonlocal total
        if torch.is_tensor(v):
            if id(v) not in vistos:
                vistos.add(id(v))
                total += v.numel() * v.element_size()
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
    for capa in cache.layers:
        walk(vars(capa))
    return total


def cache_de(out):
    return getattr(out, "cache_params", None) or out.past_key_values


def medir_velocidad(modelo, ids, largos, n_gen=24):
    """Prefill de L tokens, después n_gen tokens de a uno con el cache; mediana del tiempo por token."""
    filas = []
    for L in largos:
        out = modelo(ids[None, :L], use_cache=True)
        cache, sig = cache_de(out), out.logits[:, -1:].argmax(-1)
        b = bytes_cache(cache)
        tiempos = []
        for i in range(n_gen):
            t0 = time.perf_counter()
            out = modelo(sig, past_key_values=cache, cache_params=cache, use_cache=True,
                         cache_position=torch.tensor([L + i]))
            tiempos.append(time.perf_counter() - t0)
            cache, sig = cache_de(out), out.logits[:, -1:].argmax(-1)
        filas.append(dict(largo=L, bytes_cache=b, ms_por_token=round(1e3 * statistics.median(tiempos), 2)))
        print("  ", filas[-1], flush=True)
    return filas


def perplexity(modelo, ids, ventana=1024, n_ventanas=8):
    nll, n = 0.0, 0
    for i in range(n_ventanas):
        x = ids[None, i * ventana:(i + 1) * ventana]
        logits = modelo(x).logits[0, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n += x.shape[1] - 1
    return math.exp(nll / n), n


def recall(modelo, tok, relleno_ids, distancias, ensayos=30):
    """Al principio CLAVE = número de 4 cifras; después `d` tokens de código; al final 'assert CLAVE == '.
    Acierto = el argmax acierta TODOS los tokens del número (equivale a generar greedy). También la prob. media."""
    rng = random.Random(0)
    filas = []
    for d in distancias:
        aciertos, probs = 0, []
        for _ in range(ensayos):
            num = str(rng.randint(1000, 9999))
            ini = rng.randint(0, len(relleno_ids) - d - 1)
            a = tok(f"CLAVE_SECRETA = {num}\n\n").input_ids
            q = tok("\n\nassert CLAVE_SECRETA ==").input_ids
            r = tok(" " + num).input_ids
            x = torch.tensor([a + relleno_ids[ini:ini + d] + q + r])
            logp = modelo(x).logits[0].float().log_softmax(-1)
            pos = range(x.shape[1] - len(r) - 1, x.shape[1] - 1)
            lp = sum(logp[p, t].item() for p, t in zip(pos, r))
            ok = all(logp[p].argmax().item() == t for p, t in zip(pos, r))
            aciertos += ok
            probs.append(math.exp(lp))
        filas.append(dict(distancia=d, acierto=aciertos / ensayos, prob_media=round(statistics.mean(probs), 4)))
        print("  ", filas[-1], flush=True)
    return filas


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODELOS["Pythia 160M"])
    tok_m = AutoTokenizer.from_pretrained(MODELOS["Mamba 130M"])
    texto = "\n\n".join(open(os.path.join(STDLIB, f)).read() for f in ARCHIVOS)
    ids = tok(texto).input_ids
    assert ids == tok_m(texto).input_ids, "los tokenizers no coinciden"
    ids_t = torch.tensor(ids)
    print("tokens de código:", len(ids), flush=True)
    salida = dict(archivos=ARCHIVOS, n_tokens=len(ids), tokenizers_iguales=True, threads=1, device="cpu", modelos={})
    for nombre, repo in MODELOS.items():
        modelo = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
        largos = [256, 512, 1024, 2048] + ([4096, 8192] if "Mamba" in nombre else [])
        print(nombre, flush=True)
        r = dict(parametros=sum(p.numel() for p in modelo.parameters()))
        t0 = time.time()
        r["velocidad"] = medir_velocidad(modelo, ids_t, largos)
        ppl, n = perplexity(modelo, ids_t)
        r["perplexity"], r["tokens_ppl"] = round(ppl, 3), n
        print("  perplexity", r["perplexity"], flush=True)
        r["recall"] = recall(modelo, tok, ids, [64, 256, 512, 1024, 1900])
        r["segundos"] = round(time.time() - t0)
        salida["modelos"][nombre] = r
        json.dump(salida, open(os.path.join(AQUI, "datos", "ep10_medidas.json"), "w"), indent=1)
    print("listo", flush=True)
