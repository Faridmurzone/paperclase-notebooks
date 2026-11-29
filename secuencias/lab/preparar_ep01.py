"""ep01: mide el costo real de la atención en EleutherAI/pythia-160m (CPU, float32, esta Mac).
- tiempo de generar UN token nuevo con KV cache, según el largo n del contexto ya leído;
- tiempo de procesar el contexto entero de una vez (prefill), que es lo que costaría cada token sin cache;
- bytes de la KV cache medidos en los tensores, comparados con la cuenta 2 · capas · d · 4 bytes · n.
Repeticiones intercaladas entre largos (no todas las de un largo juntas), con warmup; se guarda la mediana.
Tokens de entrada: ids al azar con semilla fija (no hay texto de nadie).
Uso: cd lab && HF_HUB_OFFLINE=1 .venv/bin/python -I preparar_ep01.py > datos/preparar_ep01.log 2>&1 &"""
import json
import os
import random
import statistics
import time

import torch
from transformers import AutoModelForCausalLM

AQUI = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(4)
torch.manual_seed(0)
LARGOS = [128, 256, 512, 1024, 1536, 2040]
REP_DECODE, REP_PREFILL = 15, 5

m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m", dtype=torch.float32).eval()
cfg = m.config
ids = torch.randint(100, 50000, (1, max(LARGOS) + 1))


def bytes_cache(pk):
    return sum(t.numel() * t.element_size() for capa in pk.layers for t in (capa.keys, capa.values))


caches, medido = {}, {}
with torch.no_grad():
    for n in LARGOS:  # prefill una vez por largo para tener la cache de n tokens
        out = m(ids[:, :n], use_cache=True)
        caches[n] = out.past_key_values
        assert caches[n].get_seq_length() == n
        medido[n] = bytes_cache(caches[n])
        print(f"n={n}: cache {medido[n] / 2**20:.1f} MiB", flush=True)

    def un_token(n):
        pk = caches[n]
        sobra = pk.get_seq_length() - n    # la cache crece en cada llamada: volver a n antes de medir
        if sobra > 0:
            pk.crop(-sobra)
        assert pk.get_seq_length() == n
        nuevo = ids[:, n:n + 1]
        t0 = time.perf_counter()
        m(nuevo, past_key_values=pk, use_cache=True)
        return time.perf_counter() - t0

    def prefill(n):
        t0 = time.perf_counter()
        m(ids[:, :n], use_cache=False)
        return time.perf_counter() - t0

    for n in LARGOS:  # warmup
        un_token(n)
    rng = random.Random(0)
    t_dec = {n: [] for n in LARGOS}
    for r in range(REP_DECODE):
        orden = LARGOS[:]
        rng.shuffle(orden)
        for n in orden:
            t_dec[n].append(un_token(n))
    print("decode listo", flush=True)
    prefill(128)
    t_pre = {n: [] for n in LARGOS}
    for r in range(REP_PREFILL):
        orden = LARGOS[:]
        rng.shuffle(orden)
        for n in orden:
            t_pre[n].append(prefill(n))
        print(f"prefill rep {r + 1}", flush=True)

por_token_teorico = 2 * cfg.num_hidden_layers * cfg.hidden_size * 4
res = dict(
    modelo="EleutherAI/pythia-160m", dispositivo="cpu (4 threads), float32", capas=cfg.num_hidden_layers,
    d=cfg.hidden_size, heads=cfg.num_attention_heads, max_pos=cfg.max_position_embeddings,
    bytes_por_token_teorico=por_token_teorico,
    largos=LARGOS,
    kv_bytes={str(n): medido[n] for n in LARGOS},
    decode_ms={str(n): 1000 * statistics.median(t_dec[n]) for n in LARGOS},
    decode_ms_todos={str(n): [1000 * t for t in t_dec[n]] for n in LARGOS},
    prefill_ms={str(n): 1000 * statistics.median(t_pre[n]) for n in LARGOS},
    prefill_ms_todos={str(n): [1000 * t for t in t_pre[n]] for n in LARGOS},
)
for n in LARGOS:
    assert medido[n] == por_token_teorico * n, (n, medido[n], por_token_teorico * n)
os.makedirs(os.path.join(AQUI, "datos"), exist_ok=True)
json.dump(res, open(os.path.join(AQUI, "datos", "ep01_costos.json"), "w"), indent=1)
for n in LARGOS:
    print(f"n={n:5d}  decode {res['decode_ms'][str(n)]:7.2f} ms  prefill {res['prefill_ms'][str(n)]:8.1f} ms  "
          f"kv {medido[n] / 2**20:6.1f} MiB")
