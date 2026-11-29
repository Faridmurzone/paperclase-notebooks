"""Piezas comunes de ep07–ep10 (serie «Razonamiento y GRPO»): el prompt del entrenamiento de ep09, log-probs a
temperatura T y la carga del modelo con el adapter LoRA entrenado.

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _grpo import SISTEMA, modelo, prompt, logp_tokens, leer, DATOS
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat  # noqa: E402

DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos")
from _aritmetica import SISTEMA  # noqa: E402,F401  (el prompt de sistema de la serie; lo usa preparar_ep09.py)


def modelo(entrenado=False, device="cpu"):
    """(tok, model) de Qwen 0.5B, sin repetition_penalty (las muestras salen de softmax(logits/T)).
    entrenado=True le pone el adapter LoRA que guardó preparar_ep09.py.
    En CPU por defecto: el muestreo con semilla se repite exacto entre corridas (en MPS, no siempre)."""
    tok, base = cargar(device=device)
    base.generation_config.repetition_penalty = 1.0
    if not entrenado:
        return tok, base
    from peft import PeftModel
    return tok, PeftModel.from_pretrained(base, os.path.join(DATOS, "ep09_lora")).eval()


def prompt(tok, problema):
    """Igual que en preparar_ep09.py: el enunciado como turno del usuario y SISTEMA pidiendo el formato."""
    return prompt_chat(tok, problema["pregunta"], sistema=SISTEMA)


def logp_tokens(model, p_ids, c_ids, T, pad_id):
    """log π(o_t | q, o_<t) con π = softmax(logits / T), solo en la respuesta: (logp [B, Lc], máscara [B, Lc]).
    Igual que en lab/preparar_ep09.py."""
    import torch
    dev = next(model.parameters()).device
    B, Lp, Lc = len(p_ids), max(len(p) for p in p_ids), max(len(c) for c in c_ids)
    ids = torch.full((B, Lp + Lc), pad_id, dtype=torch.long)
    att = torch.zeros((B, Lp + Lc), dtype=torch.long)
    masc = torch.zeros((B, Lc))
    for b, (p, c) in enumerate(zip(p_ids, c_ids)):
        ids[b, Lp - len(p):Lp], ids[b, Lp:Lp + len(c)] = p, c
        att[b, Lp - len(p):Lp + len(c)] = 1
        masc[b, :len(c)] = 1
    ids, att, masc = ids.to(dev), att.to(dev), masc.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=Lc + 1).logits[:, :-1].float() / T
    logp = torch.gather(logits, 2, ids[:, Lp:, None]).squeeze(-1) - torch.logsumexp(logits, -1)
    return logp * masc, masc


def leer(nombre):
    return json.load(open(os.path.join(DATOS, nombre)))


# >>>
# <<<
