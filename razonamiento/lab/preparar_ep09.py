"""Entrenamiento real de ep09: GRPO + LoRA sobre Qwen/Qwen2.5-0.5B-Instruct, en problemas de aritmética sintéticos.
Se corre UNA vez (60 pasos, ~45 min en MPS con la máquina cargada); los snippets de ep09/ep10 solo leen lo que guarda en lab/datos/:
  ep09_config.json   hiperparámetros y prompt de sistema
  ep09_curvas.json   una fila por paso (reward, formato, acierto, largo, KL, clipping, ratio) + evals periódicas
  ep09_eval.json     antes/después en el set aparte: greedy (acierto estricto y laxo, formato, largo) y pass@8 / maj@8
  ep09_ejemplos.json respuestas greedy antes y después para algunos problemas del set aparte
  ep09_lora/         el adapter LoRA entrenado (peft)
Uso: .venv/bin/python -I preparar_ep09.py [--pasos 60] [--lr 1e-5] [--salida datos]   (--pasos 2 --salida /tmp/x para probar)
Datos 100 % sintéticos (lab/snippets/_aritmetica.py)."""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

import inspect  # noqa: E402
import _aritmetica  # noqa: E402
from _aritmetica import (SISTEMA, extraer_respuesta, generar_problemas, recompensa,  # noqa: E402
                         reward_formato, reward_respuesta)
from _qwen import cargar, generar_ids, prompt_chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pasos", type=int, default=60)
ap.add_argument("--salida", default=os.path.join(AQUI, "datos"))
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--sin_final", action="store_true")
args = ap.parse_args()
os.makedirs(args.salida, exist_ok=True)

CFG = dict(modelo="Qwen/Qwen2.5-0.5B-Instruct", preguntas_por_paso=8, G=8, temperatura=0.7, max_nuevos=200,
           minibatches=2, micro=8, lr=args.lr, eps=0.2, beta=0.04, lora_r=16, lora_alpha=32, lora_dropout=0.0,
           max_grad_norm=1.0, eval_cada=5, n_eval=64, n_passk=32, k=8, pasos=args.pasos, sistema=SISTEMA,
           peso_formato=0.5, niveles=[1, 2])

random.seed(0)
torch.manual_seed(0)
tok, base = cargar()
base.generation_config.repetition_penalty = 1.0   # que las muestras salgan de softmax(logits / T), sin retoques
FIN = tok.convert_tokens_to_ids("<|im_end|>")
dev = next(base.parameters()).device

# --- datos: entrenamiento y set aparte, sin enunciados repetidos ---
evaluar = generar_problemas(CFG["n_eval"] // 2, semilla=999, nivel=1) + generar_problemas(CFG["n_eval"] // 2, semilla=999, nivel=2)
vistos = {p["pregunta"] for p in evaluar}
entreno = [p for niv in CFG["niveles"] for p in generar_problemas(1500, semilla=1, nivel=niv) if p["pregunta"] not in vistos]
random.shuffle(entreno)


def prompt(p):
    """El turno del usuario es solo el enunciado; el formato lo pide SISTEMA (one-shot), como en los episodios 1–5."""
    return prompt_chat(tok, p["pregunta"], sistema=SISTEMA)


# --- LoRA: el modelo base queda congelado; con el adapter apagado es el reference model ---
model = get_peft_model(base, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                        task_type="CAUSAL_LM"))
model.eval()   # sin dropout en ningún lado: π_old y π_θ tienen que dar lo mismo con los mismos pesos
entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
totales = sum(p.numel() for p in model.parameters())
CFG.update(entrenables=entrenables, totales=totales)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["lr"], weight_decay=0.0)


def muestrear(problemas, n, T, semilla, max_nuevos=None):
    """n completions por problema. Devuelve (prompt_ids, completion_ids con <|im_end|> si terminó solo, textos)."""
    max_nuevos = max_nuevos or CFG["max_nuevos"]
    p_ids, c_ids = generar_ids([prompt(p) for p in problemas], n=n, temperatura=T, top_p=1.0, max_nuevos=max_nuevos,
                               semilla=semilla, lote=64, model=model, tok=tok)
    textos = tok.batch_decode(c_ids, skip_special_tokens=True)
    c_ids = [torch.cat([c, torch.tensor([FIN])]) if len(c) < max_nuevos else c for c in c_ids]
    return p_ids, c_ids, textos


def logp_tokens(p_ids, c_ids, T):
    """log π(o_t | q, o_<t) con π = softmax(logits / T), solo en las posiciones de la respuesta. [B, Lc] y máscara."""
    B, Lp, Lc = len(p_ids), max(len(p) for p in p_ids), max(len(c) for c in c_ids)
    ids = torch.full((B, Lp + Lc), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((B, Lp + Lc), dtype=torch.long)
    masc = torch.zeros((B, Lc))
    for b, (p, c) in enumerate(zip(p_ids, c_ids)):
        ids[b, Lp - len(p):Lp], ids[b, Lp:Lp + len(c)] = p, c
        att[b, Lp - len(p):Lp + len(c)] = 1
        masc[b, :len(c)] = 1
    ids, att, masc = ids.to(dev), att.to(dev), masc.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=Lc + 1).logits[:, :-1].float() / T
    # log softmax solo en el token elegido: logit − logsumexp (sin materializar otra matriz del tamaño del vocabulario)
    logp = torch.gather(logits, 2, ids[:, Lp:, None]).squeeze(-1) - torch.logsumexp(logits, -1)
    return logp * masc, masc


def en_micro(fn, p_ids, c_ids, *extra):
    outs = [fn(p_ids[i:i + CFG["micro"]], c_ids[i:i + CFG["micro"]], *[e[i:i + CFG["micro"]] for e in extra])
            for i in range(0, len(p_ids), CFG["micro"])]
    return outs


@torch.no_grad()
def logp_sin_grad(p_ids, c_ids, T, referencia=False):
    """log-probs por respuesta (listas de tensores en CPU, del largo de cada respuesta)."""
    res = []
    for i in range(0, len(p_ids), CFG["micro"]):
        pp, cc = p_ids[i:i + CFG["micro"]], c_ids[i:i + CFG["micro"]]
        if referencia:
            with model.disable_adapter():
                lp, _ = logp_tokens(pp, cc, T)
        else:
            lp, _ = logp_tokens(pp, cc, T)
        res += [lp[j, :len(cc[j])].cpu() for j in range(len(cc))]
    return res


def pad(lista):
    L = max(len(x) for x in lista)
    return torch.stack([F.pad(x, (0, L - len(x))) for x in lista])


@torch.no_grad()
def evaluar_greedy(problemas, adapter=True):
    def corre():
        _, c_ids, textos = muestrear(problemas, 1, 0.0, 0)
        return c_ids, textos
    if adapter:
        c_ids, textos = corre()
    else:
        with model.disable_adapter():
            c_ids, textos = corre()
    n = len(problemas)
    return dict(acierto=sum(reward_respuesta(t, p["respuesta"]) for t, p in zip(textos, problemas)) / n,
                acierto_laxo=sum(extraer_respuesta(t, estricto=False) == p["respuesta"] for t, p in zip(textos, problemas)) / n,
                formato=sum(reward_formato(t) for t in textos) / n,
                largo=sum(len(c) for c in c_ids) / n,
                truncadas=sum(len(c) >= CFG["max_nuevos"] for c in c_ids) / n), textos


@torch.no_grad()
def pass_maj(problemas, adapter=True):
    k = CFG["k"]

    def corre():
        return muestrear(problemas, k, CFG["temperatura"], 12345)[2]
    if adapter:
        textos = corre()
    else:
        with model.disable_adapter():
            textos = corre()
    pas, maj, p1 = 0, 0, 0
    for i, p in enumerate(problemas):
        grupo = textos[i * k:(i + 1) * k]
        resp = [extraer_respuesta(t) for t in grupo]
        pas += any(r == p["respuesta"] for r in resp)
        p1 += sum(r == p["respuesta"] for r in resp) / k
        validas = [r for r in resp if r is not None]
        maj += bool(validas) and Counter(validas).most_common(1)[0][0] == p["respuesta"]
    n = len(problemas)
    return dict(pass_k=pas / n, maj_k=maj / n, pass_1=p1 / n)


def guardar(nombre, obj):
    tmp = os.path.join(args.salida, nombre + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, os.path.join(args.salida, nombre))


log = open(os.path.join(args.salida, "ep09_log.txt"), "a")


def anotar(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


# el código exacto del reward con que se entrenó (lab/snippets/_aritmetica.py puede cambiar después)
CFG["fuente_reward"] = "\n\n".join(inspect.getsource(f) for f in (_aritmetica._entero, extraer_respuesta, reward_formato,
                                                                     reward_respuesta, recompensa))
guardar("ep09_config.json", CFG)
anotar(f"LoRA: {entrenables:,} entrenables de {totales:,}  · train {len(entreno)} · eval {len(evaluar)}")

# --- antes de entrenar ---
t0 = time.time()
ev0, textos0 = evaluar_greedy(evaluar, adapter=False)
curvas = dict(pasos=[], evals=[dict(paso=0, **ev0)])
anotar(f"eval paso 0: {ev0}  ({time.time() - t0:.0f}s)")

Q, G = CFG["preguntas_por_paso"], CFG["G"]
for paso in range(1, args.pasos + 1):
    t0 = time.time()
    problemas = [entreno[(paso - 1) * Q + i] for i in range(Q)]
    p_ids, c_ids, textos = muestrear(problemas, G, CFG["temperatura"], semilla=paso)
    correctas = [p["respuesta"] for p in problemas for _ in range(G)]
    R = torch.tensor([recompensa(t, c, CFG["peso_formato"]) for t, c in zip(textos, correctas)])
    fmt = sum(reward_formato(t) for t in textos) / len(textos)
    acc = sum(reward_respuesta(t, c) for t, c in zip(textos, correctas)) / len(textos)
    Rg = R.view(Q, G)
    A = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-4)).flatten()   # ventaja relativa al grupo
    mixtos = int((Rg.std(1) > 0).sum())
    t_gen = time.time() - t0

    old = logp_sin_grad(p_ids, c_ids, CFG["temperatura"])                 # π_old: los pesos con que se muestreó
    ref = logp_sin_grad(p_ids, c_ids, CFG["temperatura"], referencia=True)  # π_ref: adapter apagado
    orden = torch.randperm(Q * G).tolist()
    tam = Q * G // CFG["minibatches"]
    stats = dict(kl=[], recortados=[], ratio_min=[], ratio_max=[], ratio_dif0=None, loss=[])
    model.train()
    for mb in range(CFG["minibatches"]):
        idx = orden[mb * tam:(mb + 1) * tam]
        opt.zero_grad()
        for i in range(0, tam, CFG["micro"]):
            sub = idx[i:i + CFG["micro"]]
            lp, masc = logp_tokens([p_ids[j] for j in sub], [c_ids[j] for j in sub], CFG["temperatura"])
            lo = pad([old[j] for j in sub]).to(dev)
            lr_ = pad([ref[j] for j in sub]).to(dev)
            a = A[sub].to(dev)[:, None]
            ratio = (lp - lo).exp()
            sup = torch.min(ratio * a, ratio.clamp(1 - CFG["eps"], 1 + CFG["eps"]) * a)
            kl = (lr_ - lp).exp() - (lr_ - lp) - 1                                # estimador k3, por token
            por_resp = ((sup - CFG["beta"] * kl) * masc).sum(1) / masc.sum(1)
            loss = -por_resp.sum() / tam
            loss.backward()
            with torch.no_grad():
                m = masc.bool()
                stats["kl"].append(((kl * masc).sum() / masc.sum()).item())
                stats["recortados"].append((((ratio - 1).abs() > CFG["eps"]) & m).float().sum().item() / m.sum().item())
                stats["ratio_min"].append(ratio[m].min().item())
                stats["ratio_max"].append(ratio[m].max().item())
                stats["loss"].append(loss.item())
                if paso == 1 and mb == 0 and stats["ratio_dif0"] is None:
                    stats["ratio_dif0"] = (ratio[m] - 1).abs().max().item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CFG["max_grad_norm"])
        opt.step()
    model.eval()
    if dev.type == "mps":
        torch.mps.empty_cache()   # sin esto, el caché de MPS crece con cada forma nueva de tensor hasta trabar la máquina
    largo = sum(len(c) for c in c_ids) / len(c_ids)
    fila = dict(paso=paso, reward=R.mean().item(), formato=fmt, acierto=acc, largo=largo,
                truncadas=sum(len(c) >= CFG["max_nuevos"] for c in c_ids) / len(c_ids),
                kl=sum(stats["kl"]) / len(stats["kl"]), recortados=sum(stats["recortados"]) / len(stats["recortados"]),
                ratio_min=min(stats["ratio_min"]), ratio_max=max(stats["ratio_max"]), grupos_mixtos=mixtos,
                t_gen=t_gen, t_total=time.time() - t0,
                mem_gb=torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else 0.0)
    if stats["ratio_dif0"] is not None:
        fila["ratio_dif_paso1"] = stats["ratio_dif0"]
    curvas["pasos"].append(fila)
    anotar(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in fila.items()))
    if paso % CFG["eval_cada"] == 0 or paso == args.pasos:
        ev, _ = evaluar_greedy(evaluar)
        curvas["evals"].append(dict(paso=paso, **ev))
        if dev.type == "mps":
            torch.mps.empty_cache()
        anotar(f"eval paso {paso}: {ev}")
    guardar("ep09_curvas.json", curvas)

model.save_pretrained(os.path.join(args.salida, "ep09_lora"))
if args.sin_final:
    sys.exit(0)

# --- después: el mismo set aparte, misma decodificación, antes y después ---
ev1, textos1 = evaluar_greedy(evaluar)
sub = evaluar[:CFG["n_passk"] // 2] + evaluar[CFG["n_eval"] // 2:CFG["n_eval"] // 2 + CFG["n_passk"] // 2]
pk0, pk1 = pass_maj(sub, adapter=False), pass_maj(sub)
guardar("ep09_eval.json", dict(antes=dict(greedy=ev0, **pk0), despues=dict(greedy=ev1, **pk1),
                               n_eval=len(evaluar), n_passk=len(sub), k=CFG["k"]))
ejemplos = [dict(pregunta=p["pregunta"], respuesta=p["respuesta"], cuenta=p["cuenta"], antes=a, despues=d,
                 r_antes=recompensa(a, p["respuesta"]), r_despues=recompensa(d, p["respuesta"]))
            for p, a, d in zip(evaluar, textos0, textos1)]
guardar("ep09_ejemplos.json", ejemplos)
anotar(f"FIN · antes {pk0} {ev0}\n      después {pk1} {ev1}")
