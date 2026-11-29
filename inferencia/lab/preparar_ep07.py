"""Mediciones de ep07: speculative decoding real con Qwen2.5-0.5B (draft) y 1.5B (target), fp16 en MPS, con KV cache.
Compara contra el target solo (mismo loop, mismo muestreo). Greedy (temperatura 0) y muestreo a temperatura 1.
Las cuentas de aceptación y el muestreo se hacen en CPU en float64 con un generador con semilla.
Guarda lab/datos/ep07.json. Uso: .venv/bin/python -I preparar_ep07.py"""
import json, os, statistics, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch
from _modelo import cargar, ids_chat, sincronizar

DT = torch.float16
draft, tok = cargar("0.5B", DT)
target, _ = cargar("1.5B", DT)
dev = next(target.parameters()).device
PREGUNTAS = ["Explicá en tres frases cómo funciona un faro.",
             "Escribí una receta corta de pan casero, paso por paso.",
             "Contá una historia breve sobre un tren que cruza una montaña."]
N = 96


def dist(logits, temp):
    """logits [k, V] en el device → probabilidades float64 en CPU. temp 0 = greedy (one-hot)."""
    l = logits.float().cpu().double()
    if temp == 0:
        return torch.nn.functional.one_hot(l.argmax(-1), l.shape[-1]).double()
    return (l / temp).softmax(-1)


def alimentar(model, cache, seq, valido):
    """Recorta el cache a los primeros `valido` tokens de seq y le pasa los que faltan (sin el último)."""
    if cache.get_seq_length() > valido:
        cache.crop(valido - cache.get_seq_length())   # transformers 5: crop(-k) saca los últimos k
    return seq[valido:]


@torch.no_grad()
def solo_target(ids, temp, g):
    seq = ids[0].tolist()
    sincronizar(dev); t0 = time.perf_counter()
    out = target(ids, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    seq.append(torch.multinomial(dist(out.logits[0, -1:], temp)[0], 1, generator=g).item())
    for _ in range(N - 1):
        out = target(torch.tensor([[seq[-1]]], device=dev), past_key_values=cache, use_cache=True)
        seq.append(torch.multinomial(dist(out.logits[0, -1:], temp)[0], 1, generator=g).item())
    sincronizar(dev)
    return seq[ids.shape[1]:], time.perf_counter() - t0, N


@torch.no_grad()
def especulativo(ids, temp, gamma, g):
    T0 = ids.shape[1]
    seq = ids[0].tolist()
    sincronizar(dev); t0 = time.perf_counter()
    # prefill de los dos con el prompt menos el último token (el último se pasa en el primer paso)
    ct = target(ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    cd = draft(ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    propuestos = aceptados = evaluados = forwards_target = 0
    while len(seq) - T0 < N:
        # 1) el draft propone gamma tokens
        pend = alimentar(draft, cd, seq, cd.get_seq_length())
        xs, qs = [], []
        for _ in range(gamma):
            out = draft(torch.tensor([pend], device=dev), past_key_values=cd, use_cache=True, logits_to_keep=1)
            qs.append(dist(out.logits[0, -1:], temp)[0])
            xs.append(torch.multinomial(qs[-1], 1, generator=g).item())
            pend = [xs[-1]]
        # 2) el target evalúa el último token + los gamma propuestos en UN forward
        pend_t = alimentar(target, ct, seq, ct.get_seq_length())
        out = target(torch.tensor([pend_t + xs], device=dev), past_key_values=ct, use_cache=True,
                     logits_to_keep=gamma + 1)
        ps = dist(out.logits[0], temp)
        forwards_target += 1
        # 3) aceptar o rechazar de izquierda a derecha
        n = gamma
        for i, x in enumerate(xs):
            if torch.rand(1, generator=g, dtype=torch.float64).item() > (ps[i][x] / qs[i][x]).item():
                n = i
                break
        if n < gamma:
            resto = (ps[n] - qs[n]).clamp(min=0)
            t = torch.multinomial(resto / resto.sum(), 1, generator=g).item()
        else:
            t = torch.multinomial(ps[gamma], 1, generator=g).item()
        propuestos += gamma
        aceptados += n
        evaluados += n + 1 if n < gamma else gamma     # los de después de un rechazo ni se miran
        base = len(seq)
        seq += xs[:n] + [t]
        # 4) caches: dejar solo lo que coincide con la secuencia nueva
        alimentar(target, ct, seq, base - 1 + n + 1)        # target vio seq[:base-1] + último + xs
        alimentar(draft, cd, seq, base + min(n, gamma - 1))
    sincronizar(dev)
    nuevos = seq[T0:T0 + N]
    return nuevos, time.perf_counter() - t0, propuestos, aceptados, evaluados, forwards_target


res = {"N": N, "dtype": "float16", "dev": str(dev), "preguntas": PREGUNTAS, "corridas": []}
for temp in [0, 1]:
    for gamma in [2, 4, 6]:
        for k, preg in enumerate(PREGUNTAS):
            ids = ids_chat(tok, preg)
            if gamma == 2 and k == 0:
                solo_target(ids, temp, torch.Generator().manual_seed(0))      # calentamiento
                especulativo(ids, temp, 2, torch.Generator().manual_seed(0))
            tb, ts, iguales = [], [], []
            for rep in range(3):
                a, t_a, _ = solo_target(ids, temp, torch.Generator().manual_seed(rep))
                b, t_b, prop, acep, ev, fw = especulativo(ids, temp, gamma, torch.Generator().manual_seed(rep))
                tb.append(t_a); ts.append(t_b); iguales.append(a == b)
            fila = {"temp": temp, "gamma": gamma, "pregunta": k, "t_target": statistics.median(tb),
                    "t_espec": statistics.median(ts), "aceptacion": acep / prop, "alfa": acep / ev, "tokens_por_forward": N / fw,
                    "iguales_greedy": all(iguales) if temp == 0 else None}
            fila["speedup"] = fila["t_target"] / fila["t_espec"]
            res["corridas"].append(fila)
            print(fila, flush=True)

# costo relativo c: un paso de decode del draft contra uno del target (batch 1)
ids = ids_chat(tok, PREGUNTAS[0])
def paso_ms(model):
    with torch.no_grad():
        o = model(ids, use_cache=True); c = o.past_key_values; x = o.logits[:, -1:].argmax(-1)
        ts = []
        for i in range(30):
            sincronizar(dev); t0 = time.perf_counter()
            o = model(x, past_key_values=c, use_cache=True); sincronizar(dev)
            ts.append(time.perf_counter() - t0); x = o.logits[:, -1:].argmax(-1)
    return statistics.median(ts[5:]) * 1000
res["ms_draft"], res["ms_target"] = paso_ms(draft), paso_ms(target)
# un forward del target con 1 token contra 5 tokens (verificar gamma = 4 cuesta casi lo mismo que generar 1)
def forward_k_ms(k):
    with torch.no_grad():
        o = target(ids, use_cache=True); c = o.past_key_values
        L = c.get_seq_length(); ts = []
        for i in range(30):
            x = torch.randint(0, 1000, (1, k), device=dev)
            sincronizar(dev); t0 = time.perf_counter()
            target(x, past_key_values=c, use_cache=True, logits_to_keep=k); sincronizar(dev)
            ts.append(time.perf_counter() - t0); c.crop(-k)
    return statistics.median(ts[5:]) * 1000
res["ms_target_1"], res["ms_target_5"] = forward_k_ms(1), forward_k_ms(5)
print({k: v for k, v in res.items() if k.startswith("ms")})
json.dump(res, open(os.path.join(AQUI, "datos", "ep07.json"), "w"), indent=1, ensure_ascii=False)
