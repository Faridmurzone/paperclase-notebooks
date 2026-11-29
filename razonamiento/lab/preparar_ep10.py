"""Mediciones de ep10 sobre el adapter que entrenó preparar_ep09.py (correr después de ese, una vez; ~5 min en MPS).
Guarda lab/datos/ep10_eval.json con, para el modelo base y el entrenado, en greedy:
  - "cot": el mismo set aparte de ep09, pero con el pedido de pensar paso a paso SIN el prompt de sistema ni las
    etiquetas (hasta 512 tokens); se puntúa con extracción laxa (el último número). Separa «aprendió el formato» de
    «aprendió a calcular».
  - "nivel3": 32 problemas de nivel 3 (cuatro operaciones), que el entrenamiento nunca vio, con el mismo prompt de ep09
    (SISTEMA + el enunciado).
Datos 100 % sintéticos (lab/snippets/_aritmetica.py)."""
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402

from _aritmetica import extraer_respuesta, generar_problemas, instruccion, reward_formato, reward_respuesta  # noqa: E402
from _grpo import SISTEMA  # noqa: E402
from _qwen import cargar, generar_ids, prompt_chat  # noqa: E402

DATOS = os.path.join(AQUI, "datos")
tok, base = cargar()
base.generation_config.repetition_penalty = 1.0
model = PeftModel.from_pretrained(base, os.path.join(DATOS, "ep09_lora")).eval()
cfg = json.load(open(os.path.join(DATOS, "ep09_config.json")))

evaluar = generar_problemas(cfg["n_eval"] // 2, semilla=999, nivel=1) + generar_problemas(cfg["n_eval"] // 2, semilla=999, nivel=2)
nivel3 = generar_problemas(32, semilla=999, nivel=3)


def correr(problemas, modo, sistema, adapter, max_nuevos):
    prompts = [prompt_chat(tok, instruccion(p, modo) if modo else p["pregunta"], sistema=sistema) for p in problemas]

    def g():
        return generar_ids(prompts, n=1, temperatura=0.0, max_nuevos=max_nuevos, lote=64, model=model, tok=tok)[1]
    if adapter:
        c_ids = g()
    else:
        with model.disable_adapter():
            c_ids = g()
    textos = tok.batch_decode(c_ids, skip_special_tokens=True)
    n = len(problemas)
    return dict(acierto=sum(reward_respuesta(t, p["respuesta"]) for t, p in zip(textos, problemas)) / n,
                acierto_laxo=sum(extraer_respuesta(t, estricto=False) == p["respuesta"] for t, p in zip(textos, problemas)) / n,
                formato=sum(reward_formato(t) for t in textos) / n,
                largo=sum(len(c) for c in c_ids) / n,
                truncadas=sum(len(c) >= max_nuevos for c in c_ids) / n), textos


res = {}
for nombre, probs, modo, sis, mx in [("cot", evaluar, "cot", None, 512), ("nivel3", nivel3, None, SISTEMA, 200)]:
    res[nombre] = {}
    for etiqueta, ad in [("antes", False), ("despues", True)]:
        m, textos = correr(probs, modo, sis, ad, mx)
        res[nombre][etiqueta] = m
        res[nombre][etiqueta + "_ejemplo"] = textos[0]
        print(nombre, etiqueta, m, flush=True)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
# pass@8 y maj@8 con extracción LAXA (último número), mismos 32 problemas y semilla que ep09_eval.json
from collections import Counter  # noqa: E402
sub = evaluar[:cfg["n_passk"] // 2] + evaluar[cfg["n_eval"] // 2:cfg["n_eval"] // 2 + cfg["n_passk"] // 2]
k = cfg["k"]
res["laxo_k"] = {}
for etiqueta, ad in [("antes", False), ("despues", True)]:
    prompts = [prompt_chat(tok, p["pregunta"], sistema=SISTEMA) for p in sub]

    def g():
        return generar_ids(prompts, n=k, temperatura=cfg["temperatura"], top_p=1.0, max_nuevos=cfg["max_nuevos"],
                           semilla=12345, lote=64, model=model, tok=tok)[1]
    if ad:
        c_ids = g()
    else:
        with model.disable_adapter():
            c_ids = g()
    textos = tok.batch_decode(c_ids, skip_special_tokens=True)
    pas = maj = p1 = 0
    for i, p in enumerate(sub):
        resp = [extraer_respuesta(t, estricto=False) for t in textos[i * k:(i + 1) * k]]
        pas += any(r == p["respuesta"] for r in resp)
        p1 += sum(r == p["respuesta"] for r in resp) / k
        val = [r for r in resp if r is not None]
        maj += bool(val) and Counter(val).most_common(1)[0][0] == p["respuesta"]
    res["laxo_k"][etiqueta] = dict(pass_1=p1 / len(sub), maj_k=maj / len(sub), pass_k=pas / len(sub))
    print("laxo_k", etiqueta, res["laxo_k"][etiqueta], flush=True)
res["n"] = dict(cot=len(evaluar), nivel3=len(nivel3), passk=len(sub), k=k)
json.dump(res, open(os.path.join(DATOS, "ep10_eval.json"), "w"), indent=1, ensure_ascii=False)
