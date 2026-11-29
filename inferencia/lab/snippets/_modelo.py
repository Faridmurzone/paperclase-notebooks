"""Módulo compartido de la serie «Inferencia eficiente» (dueño: agente de ep01–ep05).

CONGELADO apenas otro episodio lo importa: no cambiar firmas ni semántica. Si hace falta algo nuevo, se AGREGA
una función nueva al final; nunca se modifica una existente.

Uso desde un snippet (los snippets corren con `python -I`, así que hay que agregar la carpeta al path):

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _modelo import cargar, generar, ...

Qué hay:
  MODELOS                      alias → id de Hugging Face (en caché; se carga con HF_HUB_OFFLINE=1)
  dispositivo()                "mps" si está la GPU de la Mac, si no "cpu"
  sincronizar(dev)             espera a que la GPU termine (sin esto, los tiempos en MPS mienten)
  cargar(alias, dtype, dev)    → (model, tok) en modo eval, sin gradientes
  ids_chat(tok, pregunta, dev) → tensor [1, T] con el prompt armado con el chat template del modelo
  generar(model, ids, n, cache=True)
                               loop greedy escrito a mano. Con cache: un forward del prompt entero (prefill)
                               y después un forward de UN token por paso pasando past_key_values (decode).
                               Sin cache: en cada paso, forward de la secuencia entera.
                               → (ids_nuevos list[int], info dict: t_prefill s, t_pasos list[s], past)
  mediana_generar(model, ids, n, cache=True, reps=5)
                               repite generar y devuelve dict con medianas: t_prefill, t_decode_tok (s/token),
                               tok_s (tokens/s del decode), t_total, ids (los de la última corrida)
  bytes_pesos(model)           bytes de todos los parámetros (los atados, embedding = lm_head, cuentan una vez)
  n_parametros(model)          cantidad de parámetros (sin duplicar los atados)
  bytes_kv(past)               bytes reales de keys + values guardados en un DynamicCache
  bytes_kv_teorico(config, n_tokens, bytes_por_numero=2, batch=1)
                               2 (K y V) · capas · kv_heads · head_dim · tokens · bytes
  TEXTO_PPL                    texto sintético fijo (en castellano, neutro) para medir perplexity
  perplexity(model, tok, texto=TEXTO_PPL)
                               exp(promedio de −log p(token | anteriores)) sobre el texto, en un forward

Los tiempos dependen de esta Mac (Apple M4 Max) y de lo que esté corriendo al mismo tiempo: medir con
repeticiones y mediana, y decir en la narración que los números absolutos son de esta máquina.
"""
import math
import os
import statistics
import time
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as _hf_logging  # noqa: E402

_hf_logging.set_verbosity_error()
_hf_logging.disable_progress_bar()

MODELOS = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
}


def dispositivo():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sincronizar(dev):
    if str(dev).startswith("mps"):
        torch.mps.synchronize()
    elif str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def cargar(alias="0.5B", dtype=torch.float32, dev=None):
    """Carga modelo y tokenizer desde la caché local. dtype: torch.float32 (default), float16 o bfloat16."""
    dev = dev or dispositivo()
    nombre = MODELOS.get(alias, alias)
    tok = AutoTokenizer.from_pretrained(nombre)
    model = AutoModelForCausalLM.from_pretrained(nombre, dtype=dtype).to(dev).eval()
    model.requires_grad_(False)
    return model, tok


def ids_chat(tok, pregunta, dev=None):
    """Prompt de chat (system por defecto de Qwen + user) listo para que el modelo responda."""
    dev = dev or dispositivo()
    mensajes = [{"role": "user", "content": pregunta}]
    texto = tok.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)
    return tok(texto, return_tensors="pt").input_ids.to(dev)


@torch.no_grad()
def generar(model, ids, n, cache=True):
    """Greedy a mano. ids: tensor [1, T]. Devuelve (ids_nuevos, info)."""
    dev = ids.device
    nuevos, t_pasos = [], []
    sincronizar(dev)
    t0 = time.perf_counter()
    out = model(ids, use_cache=cache)                    # prefill: el prompt entero de una
    sig = out.logits[:, -1].argmax(-1, keepdim=True)     # [1, 1]
    sincronizar(dev)
    t_prefill = time.perf_counter() - t0
    nuevos.append(sig.item())
    past = out.past_key_values if cache else None
    seq = torch.cat([ids, sig], dim=1)
    for _ in range(n - 1):
        t0 = time.perf_counter()
        if cache:
            out = model(sig, past_key_values=past, use_cache=True)   # decode: un token
            past = out.past_key_values
        else:
            out = model(seq, use_cache=False)                         # todo de nuevo
        sig = out.logits[:, -1].argmax(-1, keepdim=True)
        sincronizar(dev)
        t_pasos.append(time.perf_counter() - t0)
        nuevos.append(sig.item())
        seq = torch.cat([seq, sig], dim=1)
    return nuevos, {"t_prefill": t_prefill, "t_pasos": t_pasos, "past": past}


def mediana_generar(model, ids, n, cache=True, reps=5):
    """Corre generar `reps` veces (más una de calentamiento) y devuelve medianas."""
    generar(model, ids, min(n, 4), cache=cache)   # calentamiento: kernels de la GPU, cachés
    pre, dec, tot = [], [], []
    for _ in range(reps):
        nuevos, info = generar(model, ids, n, cache=cache)
        pre.append(info["t_prefill"])
        d = statistics.median(info["t_pasos"]) if info["t_pasos"] else float("nan")
        dec.append(d)
        tot.append(info["t_prefill"] + sum(info["t_pasos"]))
    t_dec = statistics.median(dec)
    return {"t_prefill": statistics.median(pre), "t_decode_tok": t_dec, "tok_s": 1.0 / t_dec,
            "t_total": statistics.median(tot), "ids": nuevos}


def n_parametros(model):
    return sum(p.numel() for p in model.parameters())


def bytes_pesos(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def bytes_kv(past):
    """Bytes reales de un DynamicCache de transformers 5 (cada capa guarda .keys y .values)."""
    total = 0
    for capa in past.layers:
        for t in (capa.keys, capa.values):
            total += t.numel() * t.element_size()
    return total


def bytes_kv_teorico(config, n_tokens, bytes_por_numero=2, batch=1):
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * n_tokens * bytes_por_numero * batch


TEXTO_PPL = (
    "El faro de la bahía se enciende todas las tardes a las siete. Lo cuida una cooperativa de vecinos que se turna "
    "por semana: cada turno revisa la lámpara, limpia los vidrios y anota en un cuaderno la hora en que pasan los barcos. "
    "En invierno el viento sopla del sur y el mar se pone gris; en verano llegan los veleros y el muelle se llena de "
    "redes, cajones y gaviotas. Para llegar al faro hay que caminar por un sendero de piedra que bordea los acantilados "
    "durante unos dos kilómetros. A mitad de camino hay un banco de madera desde donde se ven las islas. "
    "La cooperativa también mantiene una pequeña biblioteca con mapas antiguos, libros de navegación y fotografías "
    "del puerto. Los sábados por la mañana abren la puerta al público y explican cómo funciona el mecanismo de "
    "rotación: un motor eléctrico mueve un juego de lentes que concentra la luz en un haz que gira una vez cada diez "
    "segundos. Antes de que existiera el motor, alguien tenía que darle cuerda a un sistema de pesas cada cuatro horas, "
    "toda la noche. Hoy el trabajo es más tranquilo, pero el cuaderno sigue ahí, y cada turno escribe al menos una "
    "línea sobre el estado del mar, la dirección del viento y la cantidad de barcos que entraron al puerto."
)


@torch.no_grad()
def perplexity(model, tok, texto=TEXTO_PPL):
    """exp(promedio de −log p(xₜ | x<ₜ)) sobre todos los tokens del texto (menos el primero)."""
    dev = next(model.parameters()).device
    ids = tok(texto, return_tensors="pt").input_ids.to(dev)
    logits = model(ids, use_cache=False).logits.float()
    logp = torch.log_softmax(logits[0, :-1], dim=-1)
    nll = -logp.gather(1, ids[0, 1:, None]).squeeze(1)
    return math.exp(nll.mean().item())
