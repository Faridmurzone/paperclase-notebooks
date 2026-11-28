"""Generador de ep09–ep10. Dueño: rag-b. Qwen/Qwen2.5-0.5B-Instruct, greedy (sin azar), en CPU para que sea determinista.
armar_prompt() es el prompt de RAG que muestran los videos (en castellano); generar() devuelve el texto de la respuesta."""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GEN = "Qwen/Qwen2.5-0.5B-Instruct"
SISTEMA = ("Respondé la pregunta en una oración corta usando solo el contexto. "
           "Si el contexto no tiene la respuesta, decí: No sé.")
_m = {}
NO_SE = re.compile(r"\bno (lo )?s[eé]\b", re.I)


def dice_no_se(texto):
    return bool(NO_SE.search(texto))


def cargar_gen():
    if "m" not in _m:
        torch.manual_seed(0)
        tok = AutoTokenizer.from_pretrained(GEN)
        mod = AutoModelForCausalLM.from_pretrained(GEN, dtype=torch.float32).eval()
        _m["m"] = (tok, mod)
    return _m["m"]


def armar_prompt(pregunta, docs=None):
    """docs: lista de textos. Sin docs, la pregunta sola (el modelo responde con lo que sabe)."""
    if docs is None:
        return [{"role": "user", "content": f"Respondé la pregunta en una oración corta.\nPregunta: {pregunta}"}]
    contexto = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
    return [{"role": "system", "content": SISTEMA},
            {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"}]


def generar(mensajes, max_new_tokens=48):
    tok, mod = cargar_gen()
    ids = tok.apply_chat_template(mensajes, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = mod.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
