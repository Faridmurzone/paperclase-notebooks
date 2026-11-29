"""Módulo compartido de la serie «Leyes de escala» (dueño: agente de ep01–ep05).

CONGELADO desde que lo usa el agente de ep06–ep10: solo se agregan funciones nuevas; nunca se cambian la semántica
ni los defaults de lo que ya existe (cambiarlos invalidaría el caché de corridas y las curvas ya guardadas).

Qué hay acá
-----------
- Datos: el código fuente de la biblioteca estándar de Python 3.13 (solo .py; sin carpetas con «test», sin
  site-packages ni idlelib), tokenizado POR BYTES (vocabulario 256). `preparar_corpus()` lo copia UNA vez, con orden
  de archivos determinista (ruta relativa ordenada), a lab/datos/corpus.bin, y el split train/val es por archivo y
  determinista (sha1 de la ruta: ~5 % a val). `cargar_splits()` devuelve dos arrays uint8.
- Modelo: `GPT(n_layer, d_model, n_head)`, decoder-only, pre-LayerNorm, attention causal, MLP 4·d con GELU,
  embeddings de token (256 × d) y de posición (128 × d), unembedding atado al embedding de token.
- Conteo: `contar_N(modelo)` = parámetros SIN embeddings (como Kaplan et al. 2020: sin token ni posición);
  `contar_total(modelo)`. `n_aprox(n_layer, d_model)` = 12·n_layer·d² (la cuenta de Kaplan).
- FLOPs: `flops(N, D)` = 6·N·D. `flops_por_token(cfg)` = 6·N + 6·n_layer·n_ctx·d (suma la attention).
- Entrenamiento: `entrenar(cfg)` con presupuesto de tokens, AdamW, learning rate con warmup lineal + coseno,
  semilla fija, y loss de validación en checkpoints (nats y bits por byte). Cachea cada corrida en
  lab/datos/corridas/<hash>.json (el hash es de la config completa con defaults): una corrida repetida no se vuelve
  a entrenar. `corrida(cfg)` = solo leer del caché (o None).

Uso desde un snippet (se corren con `python -I`, por eso el sys.path):
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _escala as E
"""
import hashlib
import json
import math
import os
import time

import numpy as np

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(LAB, "datos")
CORRIDAS = os.path.join(DATOS, "corridas")
STDLIB = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13"
N_CTX = 128
VOCAB = 256
VERSION = 1  # entra en el hash: si alguna vez cambia la semántica de entrenar(), se sube (no debería pasar)

DEFAULTS = dict(
    n_layer=2, d_model=64, n_head=2,
    tokens=2_000_000,          # D: tokens (bytes) de entrenamiento vistos en total
    batch=64,                  # secuencias de N_CTX bytes por paso → 64·128 = 8192 tokens por paso
    lr=1e-3, lr_min_frac=0.1,  # coseno de lr a lr·lr_min_frac
    warmup=0.02,               # fracción de los pasos con warmup lineal
    weight_decay=0.0,
    unicos=None,               # None: todo el train; un entero U: solo los primeros U bytes (para repetir epochs)
    semilla=0,
    evals=40,                  # cantidad de checkpoints de validación, espaciados en log de pasos (más el final)
    eval_secs=256,             # secuencias de validación fijas (256·128 = 32 768 bytes)
)


# ----------------------------------------------------------------------------------------------------------- datos
def _archivos():
    sal = []
    for raiz, dirs, fns in os.walk(STDLIB):
        rel = os.path.relpath(raiz, STDLIB)
        partes = [] if rel == "." else rel.split(os.sep)
        if any("test" in p for p in partes) or "site-packages" in partes or "idlelib" in partes:
            dirs[:] = []
            continue
        for fn in fns:
            if fn.endswith(".py"):
                sal.append(os.path.normpath(os.path.join(rel, fn)))
    return sorted(sal)


def _es_val(ruta):
    return int(hashlib.sha1(ruta.encode()).hexdigest(), 16) % 20 == 0  # ~5 % de los archivos


def preparar_corpus():
    """Copia el corpus una sola vez a lab/datos (corpus.bin, indice.json, train.bin, val.bin). Idempotente."""
    os.makedirs(DATOS, exist_ok=True)
    if os.path.exists(os.path.join(DATOS, "val.bin")):
        return
    indice, partes, tr, va, pos = [], [], [], [], 0
    for ruta in _archivos():
        b = open(os.path.join(STDLIB, ruta), "rb").read()
        indice.append(dict(ruta=ruta, inicio=pos, largo=len(b), val=_es_val(ruta)))
        partes.append(b)
        (va if _es_val(ruta) else tr).append(b)
        pos += len(b)
    open(os.path.join(DATOS, "corpus.bin"), "wb").write(b"".join(partes))
    open(os.path.join(DATOS, "train.bin"), "wb").write(b"".join(tr))
    open(os.path.join(DATOS, "val.bin"), "wb").write(b"".join(va))
    json.dump(indice, open(os.path.join(DATOS, "indice.json"), "w"), indent=0)


def cargar_splits():
    """(train, val) como arrays uint8 de bytes."""
    preparar_corpus()
    tr = np.fromfile(os.path.join(DATOS, "train.bin"), dtype=np.uint8)
    va = np.fromfile(os.path.join(DATOS, "val.bin"), dtype=np.uint8)
    return tr, va


# ---------------------------------------------------------------------------------------------------------- modelo
def _torch():
    import torch
    return torch


def dispositivo():
    torch = _torch()
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _clases():
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Bloque(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.h = h
            self.ln1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)      # Q, K y V juntas: d × 3d
            self.proj = nn.Linear(d, d)         # salida de la attention: d × d
            self.ln2 = nn.LayerNorm(d)
            self.fc = nn.Linear(d, 4 * d)       # MLP: d × 4d
            self.out = nn.Linear(4 * d, d)      # MLP: 4d × d

        def forward(self, x):
            B, T, D = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
            q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
            return x + self.out(F.gelu(self.fc(self.ln2(x))))

    class GPT(nn.Module):
        def __init__(self, n_layer, d_model, n_head, n_ctx=N_CTX, vocab=VOCAB):
            super().__init__()
            self.cfg = dict(n_layer=n_layer, d_model=d_model, n_head=n_head)
            self.wte = nn.Embedding(vocab, d_model)   # embedding de token (atado al unembedding)
            self.wpe = nn.Embedding(n_ctx, d_model)   # embedding de posición
            self.bloques = nn.ModuleList(Bloque(d_model, n_head) for _ in range(n_layer))
            self.ln_f = nn.LayerNorm(d_model)
            self.apply(self._init)
            for n, p in self.named_parameters():      # init de GPT-2: proyecciones residuales achicadas
                if n.endswith("proj.weight") or n.endswith("out.weight"):
                    nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

        @staticmethod
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)

        def forward(self, idx):
            T = idx.shape[1]
            x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
            for b in self.bloques:
                x = b(x)
            return self.ln_f(x) @ self.wte.weight.T  # logits: (B, T, 256)

    return GPT


_GPT = None


def GPT(n_layer, d_model, n_head, **kw):
    global _GPT
    if _GPT is None:
        _GPT = _clases()
    return _GPT(n_layer, d_model, n_head, **kw)


def contar_N(modelo):
    """Parámetros sin embeddings (Kaplan): todo menos wte y wpe."""
    return sum(p.numel() for n, p in modelo.named_parameters() if not n.startswith(("wte", "wpe")))


def contar_total(modelo):
    return sum(p.numel() for p in modelo.parameters())


def n_aprox(n_layer, d_model):
    """La cuenta de Kaplan: 12·n_layer·d² (sin sesgos ni LayerNorm)."""
    return 12 * n_layer * d_model ** 2


def n_exacto(n_layer, d_model):
    """N sin embeddings de este GPT, sin instanciarlo: por bloque 12d² + 13d (pesos, sesgos y 2 LayerNorm), + LN final."""
    return n_layer * (12 * d_model ** 2 + 13 * d_model) + 2 * d_model


def flops(N, D):
    """C ≈ 6·N·D (2 del forward + 4 del backward, por parámetro y por token)."""
    return 6 * N * D


def flops_por_token(cfg, n_ctx=N_CTX):
    """6·N más la parte de attention que no depende de parámetros (Kaplan: 2·n_layer·n_ctx·d por token en el forward)."""
    return 6 * n_exacto(cfg["n_layer"], cfg["d_model"]) + 6 * cfg["n_layer"] * n_ctx * cfg["d_model"]


# --------------------------------------------------------------------------------------------------- entrenamiento
def completar(cfg):
    c = dict(DEFAULTS)
    c.update(cfg)
    desconocidas = set(cfg) - set(DEFAULTS)
    assert not desconocidas, f"claves desconocidas: {desconocidas}"
    return c


def clave(cfg):
    c = completar(cfg)
    c["_v"] = VERSION
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]


def ruta_corrida(cfg):
    return os.path.join(CORRIDAS, clave(cfg) + ".json")


def corrida(cfg):
    """La corrida cacheada (dict) o None si todavía no se entrenó."""
    r = ruta_corrida(cfg)
    return json.load(open(r)) if os.path.exists(r) else None


def lr_en(paso, pasos, c):
    """Warmup lineal y después coseno hasta lr·lr_min_frac."""
    w = max(1, int(c["warmup"] * pasos))
    if paso < w:
        return c["lr"] * (paso + 1) / w
    t = (paso - w) / max(1, pasos - w)
    return c["lr"] * (c["lr_min_frac"] + (1 - c["lr_min_frac"]) * 0.5 * (1 + math.cos(math.pi * t)))


def _pasos_eval(pasos, n):
    xs = np.unique(np.round(np.geomspace(1, pasos, n)).astype(int))
    return set(int(x) for x in xs) | {pasos}


def evaluar(modelo, val, n_secs=256, semilla=1234, dev=None):
    """Loss media de validación en nats/byte sobre n_secs ventanas fijas (siempre las mismas para todos los modelos)."""
    torch = _torch()
    dev = dev or dispositivo()
    g = np.random.default_rng(semilla)
    ini = g.integers(0, len(val) - N_CTX - 1, n_secs)
    x = torch.from_numpy(np.stack([val[i:i + N_CTX] for i in ini]).astype(np.int64)).to(dev)
    y = torch.from_numpy(np.stack([val[i + 1:i + N_CTX + 1] for i in ini]).astype(np.int64)).to(dev)
    modelo.eval()
    tot = 0.0
    with torch.no_grad():
        for k in range(0, n_secs, 64):
            lg = modelo(x[k:k + 64])
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, VOCAB), y[k:k + 64].reshape(-1), reduction="sum").item()
    modelo.train()
    return tot / (n_secs * N_CTX)


def entrenar(cfg, verbose=True, guardar_pesos=False):
    """Entrena (o devuelve del caché) y devuelve un dict con la config, N, N total, FLOPs y la curva:
    curva = [{paso, tokens, flops, lr, loss_train, loss_val (nats), bpb_val (bits por byte)}]."""
    c = completar(cfg)
    previa = corrida(cfg)
    if previa is not None:
        return previa
    torch = _torch()
    dev = dispositivo()
    tr, va = cargar_splits()
    if c["unicos"] is not None:
        tr = tr[: int(c["unicos"])]
    torch.manual_seed(c["semilla"])
    modelo = GPT(c["n_layer"], c["d_model"], c["n_head"]).to(dev)
    N, Ntot = contar_N(modelo), contar_total(modelo)
    tok_paso = c["batch"] * N_CTX
    pasos = max(1, int(round(c["tokens"] / tok_paso)))
    decay = [p for p in modelo.parameters() if p.dim() >= 2]
    resto = [p for p in modelo.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=c["weight_decay"]), dict(params=resto, weight_decay=0.0)],
                            lr=c["lr"], betas=(0.9, 0.95))
    g = np.random.default_rng(c["semilla"])
    evals = _pasos_eval(pasos, c["evals"])
    curva, t0, acum, nacum = [], time.time(), 0.0, 0
    l0 = evaluar(modelo, va, c["eval_secs"], dev=dev)
    curva.append(dict(paso=0, tokens=0, flops=0, lr=0.0, loss_train=None, loss_val=l0, bpb_val=l0 / math.log(2)))
    for paso in range(1, pasos + 1):
        lr = lr_en(paso - 1, pasos, c)
        for gr in opt.param_groups:
            gr["lr"] = lr
        ini = g.integers(0, len(tr) - N_CTX - 1, c["batch"])
        xb = np.stack([tr[i:i + N_CTX + 1] for i in ini]).astype(np.int64)
        xb = torch.from_numpy(xb).to(dev)
        lg = modelo(xb[:, :-1])
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, VOCAB), xb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        if paso in evals:
            acum += loss.item()
            nacum += 1
            lv = evaluar(modelo, va, c["eval_secs"], dev=dev)
            D = paso * tok_paso
            curva.append(dict(paso=paso, tokens=D, flops=flops(N, D), lr=lr, loss_train=acum / nacum,
                              loss_val=lv, bpb_val=lv / math.log(2)))
            acum, nacum = 0.0, 0
            if verbose:
                print(f"  N={N:>9,} paso {paso:>6}/{pasos} D={D:>11,} val={lv:.4f} nats "
                      f"({lv / math.log(2):.3f} bpb) {time.time() - t0:6.1f}s", flush=True)
    res = dict(cfg=c, clave=clave(cfg), N=N, N_total=Ntot, tokens_por_paso=tok_paso, pasos=pasos,
               flops=flops(N, pasos * tok_paso), segundos=round(time.time() - t0, 1), dispositivo=dev,
               loss_val=curva[-1]["loss_val"], bpb_val=curva[-1]["bpb_val"], curva=curva)
    os.makedirs(CORRIDAS, exist_ok=True)
    tmp = ruta_corrida(cfg) + ".tmp"
    json.dump(res, open(tmp, "w"), indent=0)
    os.replace(tmp, ruta_corrida(cfg))
    if guardar_pesos:
        torch.save(modelo.state_dict(), ruta_corrida(cfg)[:-5] + ".pt")
    return res


# ------------------------------------------------------------------------------------------- barrido principal
def lr_kaplan(N):
    """Regla de Kaplan et al. 2020 (apéndice D.6, ec. D.1): LR(N) ≈ 0,003239 − 0,0001395·ln(N)."""
    return 0.003239 - 0.0001395 * math.log(N)


def lr_serie(N):
    """Learning rate del barrido principal. La regla de Kaplan da ~0,002 para los modelos más chicos, y en una sonda
    corta (5 M de bytes por corrida, lab/datos/corridas) los chicos querían mucho más: ~0,02 con 6,6 mil parámetros,
    ~0,005 con 85 mil, ~0,002 desde 300 mil. Regla: 0,002·(N/3·10⁵)^(−0,6), recortada entre 0,0015 y 0,02."""
    return min(2e-2, max(1.5e-3, 2e-3 * (N / 3e5) ** -0.6))


# Los 7 tamaños del barrido principal (lab/preparar_barrido.py): datos de sobra (40 M de bytes ≈ 4,2 epochs del train),
# learning rate según lr_serie(N) y 60 checkpoints de validación espaciados en log. Lo usan ep04, ep06 y ep09.
FORMAS_BARRIDO = [(2, 16, 2), (2, 32, 2), (3, 48, 3), (4, 80, 4), (4, 128, 4), (6, 176, 4), (6, 256, 8)]


def cfg_barrido(n_layer, d_model, n_head):
    return dict(n_layer=n_layer, d_model=d_model, n_head=n_head, tokens=40_000_000,
                lr=round(lr_serie(n_exacto(n_layer, d_model)), 6), evals=60)


BARRIDO = [cfg_barrido(*f) for f in FORMAS_BARRIDO]


def barrido():
    """Las corridas del barrido principal que ya terminaron (lista de dicts, ordenadas por N)."""
    return sorted([r for r in (corrida(c) for c in BARRIDO) if r is not None], key=lambda r: r["N"])


def cargar_modelo(cfg, dev="cpu"):
    """El GPT entrenado de una corrida cacheada que se guardó con guardar_pesos=True (o None)."""
    torch = _torch()
    ruta = ruta_corrida(cfg)[:-5] + ".pt"
    if not os.path.exists(ruta):
        return None
    c = completar(cfg)
    m = GPT(c["n_layer"], c["d_model"], c["n_head"])
    m.load_state_dict(torch.load(ruta, map_location=dev))
    return m.to(dev).eval()


def evaluar_completo(modelo, dev=None, lote=64):
    """Loss en nats/byte sobre TODO val.bin, en ventanas consecutivas de 129 bytes (paso 128): cada byte de val se
    predice una vez. Más lento que evaluar(), pero sin muestreo."""
    torch = _torch()
    dev = dev or dispositivo()
    _, va = cargar_splits()
    n = (len(va) - 1) // N_CTX
    idx = np.arange(n) * N_CTX
    modelo = modelo.to(dev).eval()
    tot = 0.0
    with torch.no_grad():
        for k in range(0, n, lote):
            v = np.stack([va[i:i + N_CTX + 1] for i in idx[k:k + lote]]).astype(np.int64)
            v = torch.from_numpy(v).to(dev)
            lg = modelo(v[:, :-1])
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, VOCAB), v[:, 1:].reshape(-1), reduction="sum").item()
    return tot / (n * N_CTX)


# ------------------------------------------------------------------- datos limitados con archivos al azar (ep05)
def train_mezclado(semilla=0):
    """Los archivos de train en un orden al azar fijo (concatenados). Con `unicos`=U, entrenar() usa los primeros U
    bytes del train ORDENADO alfabéticamente (pocos paquetes: no representativo); entrenar_mezclado() usa los primeros
    U bytes de este orden mezclado, que sí se parecen a val."""
    preparar_corpus()
    indice = [i for i in json.load(open(os.path.join(DATOS, "indice.json"))) if not i["val"]]
    corpus = np.fromfile(os.path.join(DATOS, "corpus.bin"), dtype=np.uint8)
    orden = np.random.default_rng(semilla).permutation(len(indice))
    return np.concatenate([corpus[indice[k]["inicio"]:indice[k]["inicio"] + indice[k]["largo"]] for k in orden])


def ruta_corrida_mezclada(cfg):
    return os.path.join(CORRIDAS, clave(cfg) + "-mez.json")


def corrida_mezclada(cfg):
    r = ruta_corrida_mezclada(cfg)
    return json.load(open(r)) if os.path.exists(r) else None


def entrenar_mezclado(cfg, verbose=True):
    """Igual que entrenar() (misma receta, mismo loop), pero `unicos` toma bytes de archivos elegidos al azar
    (train_mezclado). Cachea en corridas/<hash>-mez.json."""
    previa = corrida_mezclada(cfg)
    if previa is not None:
        return previa
    c = completar(cfg)
    torch = _torch()
    dev = dispositivo()
    _, va = cargar_splits()
    tr = train_mezclado()
    if c["unicos"] is not None:
        tr = tr[: int(c["unicos"])]
    torch.manual_seed(c["semilla"])
    modelo = GPT(c["n_layer"], c["d_model"], c["n_head"]).to(dev)
    N, Ntot = contar_N(modelo), contar_total(modelo)
    tok_paso = c["batch"] * N_CTX
    pasos = max(1, int(round(c["tokens"] / tok_paso)))
    decay = [p for p in modelo.parameters() if p.dim() >= 2]
    resto = [p for p in modelo.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=c["weight_decay"]), dict(params=resto, weight_decay=0.0)],
                            lr=c["lr"], betas=(0.9, 0.95))
    g = np.random.default_rng(c["semilla"])
    evals = _pasos_eval(pasos, c["evals"])
    l0 = evaluar(modelo, va, c["eval_secs"], dev=dev)
    curva, t0 = [dict(paso=0, tokens=0, flops=0, lr=0.0, loss_train=None, loss_val=l0, bpb_val=l0 / math.log(2))], time.time()
    for paso in range(1, pasos + 1):
        lr = lr_en(paso - 1, pasos, c)
        for gr in opt.param_groups:
            gr["lr"] = lr
        ini = g.integers(0, len(tr) - N_CTX - 1, c["batch"])
        xb = torch.from_numpy(np.stack([tr[i:i + N_CTX + 1] for i in ini]).astype(np.int64)).to(dev)
        loss = torch.nn.functional.cross_entropy(modelo(xb[:, :-1]).reshape(-1, VOCAB), xb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        if paso in evals:
            lv = evaluar(modelo, va, c["eval_secs"], dev=dev)
            D = paso * tok_paso
            curva.append(dict(paso=paso, tokens=D, flops=flops(N, D), lr=lr, loss_train=loss.item(),
                              loss_val=lv, bpb_val=lv / math.log(2)))
            if verbose:
                print(f"  [mez] N={N:>9,} paso {paso:>6}/{pasos} val={lv:.4f} {time.time() - t0:6.1f}s", flush=True)
    res = dict(cfg=c, clave=clave(cfg) + "-mez", N=N, N_total=Ntot, tokens_por_paso=tok_paso, pasos=pasos,
               flops=flops(N, pasos * tok_paso), segundos=round(time.time() - t0, 1), dispositivo=dev,
               loss_val=curva[-1]["loss_val"], bpb_val=curva[-1]["bpb_val"], curva=curva)
    os.makedirs(CORRIDAS, exist_ok=True)
    tmp = ruta_corrida_mezclada(cfg) + ".tmp"
    json.dump(res, open(tmp, "w"), indent=0)
    os.replace(tmp, ruta_corrida_mezclada(cfg))
    return res
