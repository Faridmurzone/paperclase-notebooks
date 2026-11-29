"""Utilidades compartidas para Qwen/Qwen2.5-0.5B-Instruct (serie «Razonamiento y GRPO»).

Lo importan los snippets de todos los episodios. No cambiar las firmas sin avisar.

Uso desde un snippet (los snippets corren con `python -I`, así que hay que agregar la carpeta al path):

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _qwen import cargar, prompt_chat, generar, logprobs_respuesta, logprobs_tokens

Funciones:
    cargar(device=None, dtype=torch.float32)  -> (tok, model)       carga una sola vez, offline, en eval()
    prompt_chat(tok, pregunta, sistema=None)  -> str                aplica el chat template + inicio de la respuesta
    generar(prompts, n=1, temperatura=0.0, top_p=1.0, max_nuevos=256, semilla=0, lote=64, model=None, tok=None)
                                              -> list[list[str]]    n muestras por prompt (temperatura 0 = greedy)
    generar_ids(...)                          -> (prompt_ids, completion_ids) listas de tensores 1D, sin padding
    logprobs_respuesta(prompt, respuesta, model=None, tok=None)
                                              -> (logp [T], tokens [T])  log-prob de cada token de la respuesta
    logprobs_tokens(model, prompt_ids, completion_ids, pad_id)
                                              -> (logp [B, T], mascara [B, T])  en lote y CON gradiente si el modelo
                                                 lo tiene activado (para policy gradient / GRPO)

Notas:
- HF_HUB_OFFLINE=1 lo pone correr_snippets.py; acá también se fuerza por si se corre a mano.
- device por defecto: "mps" si está disponible, si no "cpu". El muestreo usa torch.manual_seed(semilla), así que en el
  mismo hardware la corrida se repite; entre CPU y MPS los números pueden cambiar.
- generation_config de Qwen trae repetition_penalty=1.1, temperature=0.7, top_p=0.8, top_k=20: acá se pisan TODOS.
  Greedy = argmax puro; con temperatura, softmax(logits/T) con top-p y sin top-k ni penalización (lo que dicen las fórmulas).
- La respuesta generada se corta en el primer token de fin (<|im_end|> o <|endoftext|>), que no se incluye.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MODELO = "Qwen/Qwen2.5-0.5B-Instruct"
_CACHE = {}


def dispositivo():
    """QWEN_DEVICE=cpu|mps fuerza el device (útil si la GPU está ocupada con otra cosa)."""
    if os.environ.get("QWEN_DEVICE"):
        return os.environ["QWEN_DEVICE"]
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cargar(device=None, dtype=torch.float32):
    """Carga tokenizer y modelo una sola vez por proceso. Devuelve (tok, model) con el modelo en eval()."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    device = device or dispositivo()
    clave = (device, dtype)
    if clave not in _CACHE:
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        tok = AutoTokenizer.from_pretrained(MODELO)
        tok.padding_side = "left"          # para generar en lote, el relleno va a la izquierda
        model = AutoModelForCausalLM.from_pretrained(MODELO, dtype=dtype).to(device).eval()
        _CACHE[clave] = (tok, model)
    return _CACHE[clave]


def prompt_chat(tok, pregunta, sistema=None):
    """Arma el texto que ve el modelo: chat template de Qwen con el turno del usuario y el inicio del asistente.
    Sin `sistema`, Qwen pone su system prompt por defecto («You are Qwen, created by Alibaba Cloud…»)."""
    msgs = ([{"role": "system", "content": sistema}] if sistema else []) + [{"role": "user", "content": pregunta}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _fin_ids(tok):
    ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    return {i for i in ids if i is not None}


@torch.no_grad()
def generar_ids(prompts, n=1, temperatura=0.0, top_p=1.0, max_nuevos=256, semilla=0, lote=64, model=None, tok=None):
    """Genera n completions por prompt. Devuelve (prompt_ids, completion_ids): dos listas de largo len(prompts)*n,
    en orden [p0 m0, p0 m1, …, p1 m0, …], con tensores 1D en CPU, sin padding y sin el token de fin."""
    if model is None or tok is None:
        tok, model = cargar()
    dev = next(model.parameters()).device
    fin = _fin_ids(tok)
    pedidos = [p for p in prompts for _ in range(n)]
    p_ids, c_ids = [], []
    torch.manual_seed(semilla)
    for i in range(0, len(pedidos), lote):
        parte = pedidos[i:i + lote]
        enc = tok(parte, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        # repetition_penalty=1: Qwen trae 1.1 por defecto en generation_config; acá se muestrea de la distribución pura
        kw = dict(max_new_tokens=max_nuevos, pad_token_id=tok.pad_token_id, repetition_penalty=1.0)
        if temperatura and temperatura > 0:
            kw.update(do_sample=True, temperature=temperatura, top_p=top_p, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = model.generate(**enc, **kw).cpu()
        largo = enc.input_ids.shape[1]
        for j in range(len(parte)):
            pid = enc.input_ids[j][enc.attention_mask[j].bool()].cpu()
            c = out[j, largo:]
            corte = next((k for k, t in enumerate(c.tolist()) if t in fin), len(c))
            p_ids.append(pid)
            c_ids.append(c[:corte])
    return p_ids, c_ids


def generar(prompts, n=1, temperatura=0.0, top_p=1.0, max_nuevos=256, semilla=0, lote=64, model=None, tok=None):
    """Como generar_ids pero devuelve texto: lista (una por prompt) de listas de n strings."""
    if model is None or tok is None:
        tok, model = cargar()
    _, c_ids = generar_ids(prompts, n, temperatura, top_p, max_nuevos, semilla, lote, model, tok)
    textos = tok.batch_decode(c_ids, skip_special_tokens=True)
    return [textos[i * n:(i + 1) * n] for i in range(len(prompts))]


def logprobs_tokens(model, prompt_ids, completion_ids, pad_id):
    """Log-prob de cada token de cada completion, condicionado al prompt y a los tokens anteriores.
    prompt_ids, completion_ids: listas de tensores 1D (como devuelve generar_ids).
    Devuelve (logp, mascara), ambos [B, T_max] en el device del modelo; mascara = 1 donde hay token real.
    No usa no_grad: si el modelo tiene requires_grad, logp tiene gradiente (para la pérdida de policy gradient)."""
    dev = next(model.parameters()).device
    B = len(prompt_ids)
    Lp = max(len(p) for p in prompt_ids)
    Lc = max(1, max(len(c) for c in completion_ids))
    ids = torch.full((B, Lp + Lc), pad_id, dtype=torch.long)
    att = torch.zeros((B, Lp + Lc), dtype=torch.long)
    masc = torch.zeros((B, Lc))
    for b, (p, c) in enumerate(zip(prompt_ids, completion_ids)):
        ids[b, Lp - len(p):Lp] = p                    # prompt alineado a la derecha (relleno a la izquierda)
        ids[b, Lp:Lp + len(c)] = c                    # completion a continuación
        att[b, Lp - len(p):Lp + len(c)] = 1
        masc[b, :len(c)] = 1
    ids, att, masc = ids.to(dev), att.to(dev), masc.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)           # posiciones correctas con relleno a la izquierda
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos).logits
    logits = logits[:, Lp - 1:Lp - 1 + Lc].float()     # el logit en t predice el token t+1
    logp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, Lp:Lp + Lc, None]).squeeze(-1)
    return logp * masc, masc


@torch.no_grad()
def logprobs_respuesta(prompt, respuesta, model=None, tok=None):
    """Log-prob por token de un texto `respuesta` que sigue a `prompt` (ambos strings).
    Devuelve (logp [T] en CPU, tokens [T] como strings)."""
    if model is None or tok is None:
        tok, model = cargar()
    p = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    c = tok(respuesta, return_tensors="pt", add_special_tokens=False).input_ids[0]
    logp, _ = logprobs_tokens(model, [p], [c], tok.pad_token_id)
    return logp[0, :len(c)].cpu(), tok.convert_ids_to_tokens(c.tolist())


# (marcadores vacíos para que correr_snippets.py sin prefijo no falle con este módulo)
# >>>
# <<<
