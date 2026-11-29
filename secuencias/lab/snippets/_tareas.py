"""Módulo compartido de la serie «Secuencias sin atención»: tareas sintéticas, loop de entrenamiento y modelos mínimos.

Dueño: agente de ep01–ep05. CONGELADO apenas otro agente lo usa: desde ahí solo se AGREGAN funciones; nunca se cambian
semántica ni defaults de lo que ya existe.

Uso desde un snippet (corren con `python -I`, así que hay que agregar la carpeta al path):

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _tareas import tarea_copiar, crear_modelo, entrenar, evaluar

TAREAS. Cada generador devuelve un `Lote(x, y, mascara, vocab)`:
  x        LongTensor (B, T): tokens de entrada.
  y        LongTensor (B, T): token objetivo en cada posición (0 donde no se evalúa).
  mascara  BoolTensor (B, T): True donde se calcula pérdida y accuracy.
  vocab    int: tamaño total del vocabulario (incluye 0 = relleno/ruido y los separadores).
  Convención causal: en la posición t el modelo vio x[0..t] y tiene que predecir y[t].
  Todas reciben `n` (cantidad de secuencias) y `seed` (mismo seed → mismo lote, siempre en CPU).

  tarea_copiar(n, largo=10, n_simbolos=8, espera=0, seed=0)
      x = d₁..d_L, 0×espera, SEP, 0×(L−1)          (T = 2L + espera)
      y en las últimas L posiciones = d₁..d_L.     Símbolos 1..n_simbolos; SEP = n_simbolos+1; vocab = n_simbolos+2.
  tarea_copia_selectiva(n, n_datos=4, largo=32, n_simbolos=8, seed=0)
      x = `largo` posiciones de ruido (0) con n_datos símbolos en posiciones al azar (orden creciente),
          después SEP y 0×(n_datos−1)             (T = largo + n_datos)
      y en las últimas n_datos posiciones = los símbolos en orden.  Mismos ids que copiar.
  tarea_recall(n, n_pares=8, n_consultas=4, n_claves=16, n_valores=16, seed=0)      (estilo MQAR)
      x = k₁ v₁ k₂ v₂ … k_P v_P, q₁ … q_Q           (T = 2P + Q); claves distintas dentro de cada secuencia,
          cada consulta es una clave que apareció (sin repetir).
      y en cada posición de consulta = el valor de esa clave.
      ids: claves 1..n_claves, valores n_claves+1..n_claves+n_valores; vocab = 1+n_claves+n_valores.

MODELOS. `crear_modelo(tipo, vocab, d=64, capas=1, seed=0, **kw)` → `ModeloSecuencia`, forward(x (B,T)) → logits (B,T,vocab).
  tipo ∈ {"rnn", "lstm", "gru", "lineal", "softmax"}.
  Estructura: embedding (+ posicional aprendida solo en "lineal" y "softmax") → `capas` bloques pre-norm
  [x + mezclador(LN(x)); x + MLP(LN(x))] → LN → cabeza lineal. El mezclador es lo único que cambia entre tipos.
  Para otros mezcladores (p. ej. S4D o Mamba de _ssm.py): ModeloSecuencia(vocab, d, capas, mezclador=lambda d: MiCapa(d)),
  donde MiCapa.forward((B,T,d)) → (B,T,d).
  Celdas escritas a mano, con los MISMOS nombres y orden de compuertas que torch (weight_ih, weight_hh, bias_ih, bias_hh):
    CeldaRNN  (Elman, tanh)   — compatible con nn.RNN
    CeldaLSTM (i, f, g, o)    — compatible con nn.LSTM; CeldaLSTM(d_in, d_h, sesgo_forget=0.0) (p. ej. 2.0 para recordar lejos)
    CeldaGRU  (r, z, n)       — compatible con nn.GRU
  ModeloRecurrente(vocab, d, celda): sin bloques ni MLP, embedding → celda → cabeza (la RNN «de libro»).
  CapaRecurrente(celda).forward(x, estado=None, devolver_estado=False) recorre la secuencia con un loop.
  LinearAttention(d, cabezas=1, modo="paralelo"|"recurrente"): φ(x) = elu(x)+1 (Katharopoulos et al. 2020), causal;
    los dos modos dan la misma salida (hasta error de redondeo).
  AtencionSoftmax(d, cabezas=1): causal, escalada por √dₖ.

ENTRENAMIENTO.
  entrenar(modelo, generar, pasos=500, batch=64, lr=3e-3, clip=1.0, seed=0, cada=100, n_eval=512, verbose=False)
      generar(n, seed) → Lote (usá functools.partial sobre una tarea). Un lote nuevo por paso (seed = seed*100003+paso).
      AdamW (weight_decay 0), entropía cruzada solo en la máscara, gradient clipping a `clip` (None = sin clip).
      Devuelve historia: lista de dict(paso, perdida, acc_token, acc_secuencia), evaluada cada `cada` pasos
      (y al final) sobre un lote fijo de n_eval con seed 999_999 + seed.
  evaluar(modelo, lote) → dict(perdida, acc_token, acc_secuencia)
      acc_token = fracción de posiciones enmascaradas acertadas; acc_secuencia = fracción de secuencias con TODAS acertadas.
Todo corre en CPU (los modelos son de juguete).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- tareas
@dataclass
class Lote:
    x: torch.Tensor
    y: torch.Tensor
    mascara: torch.Tensor
    vocab: int


def _gen(seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def tarea_copiar(n, largo=10, n_simbolos=8, espera=0, seed=0):
    g = _gen(seed)
    sep = n_simbolos + 1
    datos = torch.randint(1, n_simbolos + 1, (n, largo), generator=g)
    T = 2 * largo + espera
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.zeros(n, T, dtype=torch.long)
    m = torch.zeros(n, T, dtype=torch.bool)
    x[:, :largo] = datos
    x[:, largo + espera] = sep
    y[:, largo + espera:] = datos
    m[:, largo + espera:] = True
    return Lote(x, y, m, n_simbolos + 2)


def tarea_copia_selectiva(n, n_datos=4, largo=32, n_simbolos=8, seed=0):
    assert n_datos <= largo
    g = _gen(seed)
    sep = n_simbolos + 1
    T = largo + n_datos
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.zeros(n, T, dtype=torch.long)
    m = torch.zeros(n, T, dtype=torch.bool)
    datos = torch.randint(1, n_simbolos + 1, (n, n_datos), generator=g)
    for b in range(n):
        pos = torch.randperm(largo, generator=g)[:n_datos].sort().values
        x[b, pos] = datos[b]
    x[:, largo] = sep
    y[:, largo:] = datos
    m[:, largo:] = True
    return Lote(x, y, m, n_simbolos + 2)


def tarea_recall(n, n_pares=8, n_consultas=4, n_claves=16, n_valores=16, seed=0):
    assert n_pares <= n_claves and n_consultas <= n_pares
    g = _gen(seed)
    T = 2 * n_pares + n_consultas
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.zeros(n, T, dtype=torch.long)
    m = torch.zeros(n, T, dtype=torch.bool)
    for b in range(n):
        claves = torch.randperm(n_claves, generator=g)[:n_pares] + 1
        valores = torch.randint(0, n_valores, (n_pares,), generator=g) + n_claves + 1
        x[b, 0:2 * n_pares:2] = claves
        x[b, 1:2 * n_pares:2] = valores
        cuales = torch.randperm(n_pares, generator=g)[:n_consultas]
        x[b, 2 * n_pares:] = claves[cuales]
        y[b, 2 * n_pares:] = valores[cuales]
    m[:, 2 * n_pares:] = True
    return Lote(x, y, m, 1 + n_claves + n_valores)


# ---------------------------------------------------------------------------------------------- celdas recurrentes
class _Celda(nn.Module):
    """Base: pesos con los mismos nombres y forma que nn.RNN/LSTM/GRU (capa 0, sin el sufijo _l0)."""
    n_bloques = 1

    def __init__(self, d_in, d_h):
        super().__init__()
        k = self.n_bloques * d_h
        self.d_in, self.d_h = d_in, d_h
        self.weight_ih = nn.Parameter(torch.empty(k, d_in))
        self.weight_hh = nn.Parameter(torch.empty(k, d_h))
        self.bias_ih = nn.Parameter(torch.empty(k))
        self.bias_hh = nn.Parameter(torch.empty(k))
        lim = 1 / math.sqrt(d_h)  # misma inicialización que torch
        for p in self.parameters():
            nn.init.uniform_(p, -lim, lim)

    def estado_inicial(self, B):
        return torch.zeros(B, self.d_h)


class CeldaRNN(_Celda):
    """Elman: hₜ = tanh(W_ih xₜ + b_ih + W_hh hₜ₋₁ + b_hh)."""

    def forward(self, x, h):
        return torch.tanh(x @ self.weight_ih.T + self.bias_ih + h @ self.weight_hh.T + self.bias_hh)


class CeldaLSTM(_Celda):
    """LSTM con compuertas en el orden de torch: i (input), f (forget), g (candidato), o (output). Estado = (h, c)."""
    n_bloques = 4

    def __init__(self, d_in, d_h, sesgo_forget=0.0):
        super().__init__(d_in, d_h)
        if sesgo_forget:  # truco clásico: arrancar con f ≈ σ(sesgo) cerca de 1, para que recuerde desde el principio
            with torch.no_grad():
                self.bias_ih[d_h:2 * d_h] = sesgo_forget
                self.bias_hh[d_h:2 * d_h] = 0.0

    def estado_inicial(self, B):
        return (torch.zeros(B, self.d_h), torch.zeros(B, self.d_h))

    def forward(self, x, estado):
        h, c = estado
        z = x @ self.weight_ih.T + self.bias_ih + h @ self.weight_hh.T + self.bias_hh
        i, f, g, o = z.chunk(4, dim=-1)
        i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return (h, c)


class CeldaGRU(_Celda):
    """GRU en el orden de torch: r (reset), z (update), n (candidato). hₜ = (1−z)·n + z·hₜ₋₁."""
    n_bloques = 3

    def forward(self, x, h):
        gi = x @ self.weight_ih.T + self.bias_ih
        gh = h @ self.weight_hh.T + self.bias_hh
        ir, iz, in_ = gi.chunk(3, dim=-1)
        hr, hz, hn = gh.chunk(3, dim=-1)
        r = torch.sigmoid(ir + hr)
        z = torch.sigmoid(iz + hz)
        n = torch.tanh(in_ + r * hn)
        return (1 - z) * n + z * h


class CapaRecurrente(nn.Module):
    """Recorre (B, T, d) con una celda, token a token. Devuelve las salidas h de cada paso (B, T, d_h)."""

    def __init__(self, celda):
        super().__init__()
        self.celda = celda

    def forward(self, x, estado=None, devolver_estado=False):
        B, T, _ = x.shape
        if estado is None:
            estado = self.celda.estado_inicial(B)
        salidas = []
        for t in range(T):
            estado = self.celda(x[:, t], estado)
            salidas.append(estado[0] if isinstance(estado, tuple) else estado)
        y = torch.stack(salidas, dim=1)
        return (y, estado) if devolver_estado else y


class ModeloRecurrente(nn.Module):
    """La versión mínima, sin bloques: embedding → una celda recurrente → cabeza lineal.
    ModeloRecurrente(vocab, d, CeldaLSTM(d, d, sesgo_forget=2.0)). forward(x (B,T)) → logits (B,T,vocab)."""

    def __init__(self, vocab, d, celda):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.rnn = CapaRecurrente(celda)
        self.cabeza = nn.Linear(celda.d_h, vocab)

    def forward(self, x):
        return self.cabeza(self.rnn(self.emb(x)))


# ---------------------------------------------------------------------------------------------- atención
def phi_elu(x):
    """Feature map de Katharopoulos et al. 2020: elu(x) + 1 (siempre positivo)."""
    return F.elu(x) + 1


class LinearAttention(nn.Module):
    """Linear attention causal. paralelo: (φ(Q)φ(K)ᵀ ⊙ M) V / normalizador.
    recurrente: Sₜ = Sₜ₋₁ + φ(kₜ) vₜᵀ, zₜ = zₜ₋₁ + φ(kₜ), salidaₜ = φ(qₜ)ᵀ Sₜ / φ(qₜ)ᵀ zₜ."""

    def __init__(self, d, cabezas=1, modo="paralelo"):
        super().__init__()
        assert d % cabezas == 0
        self.h, self.dk, self.modo = cabezas, d // cabezas, modo
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def _qkv(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)  # (B, h, T, dk)
        return phi_elu(q), phi_elu(k), v

    def forward(self, x, modo=None):
        modo = modo or self.modo
        B, T, d = x.shape
        q, k, v = self._qkv(x)
        if modo == "paralelo":
            A = (q @ k.transpose(-1, -2)).tril()                 # (B, h, T, T), sin softmax
            y = (A @ v) / A.sum(-1, keepdim=True).clamp_min(1e-6)
        else:
            S = x.new_zeros(B, self.h, self.dk, self.dk)        # estado: matriz dk × dk por cabeza
            z = x.new_zeros(B, self.h, self.dk)
            ys = []
            for t in range(T):
                S = S + k[:, :, t, :, None] * v[:, :, t, None, :]
                z = z + k[:, :, t]
                num = (q[:, :, t, None, :] @ S).squeeze(-2)
                den = (q[:, :, t] * z).sum(-1, keepdim=True).clamp_min(1e-6)
                ys.append(num / den)
            y = torch.stack(ys, dim=2)
        return self.out(y.transpose(1, 2).reshape(B, T, d))


class AtencionSoftmax(nn.Module):
    """Atención softmax causal estándar, la referencia."""

    def __init__(self, d, cabezas=1):
        super().__init__()
        assert d % cabezas == 0
        self.h, self.dk = cabezas, d // cabezas
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        y = s.softmax(-1) @ v
        return self.out(y.transpose(1, 2).reshape(B, T, d))


# ---------------------------------------------------------------------------------------------- modelo
class Bloque(nn.Module):
    def __init__(self, d, mezclador):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mezclador = mezclador
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.mezclador(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ModeloSecuencia(nn.Module):
    def __init__(self, vocab, d, capas, mezclador, max_len=None):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d) if max_len else None
        self.bloques = nn.ModuleList([Bloque(d, mezclador(d)) for _ in range(capas)])
        self.ln = nn.LayerNorm(d)
        self.cabeza = nn.Linear(d, vocab)

    def forward(self, x):
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.bloques:
            h = b(h)
        return self.cabeza(self.ln(h))


MEZCLADORES = {
    "rnn": lambda d, **kw: CapaRecurrente(CeldaRNN(d, d)),
    "lstm": lambda d, **kw: CapaRecurrente(CeldaLSTM(d, d)),
    "gru": lambda d, **kw: CapaRecurrente(CeldaGRU(d, d)),
    "lineal": lambda d, cabezas=1, **kw: LinearAttention(d, cabezas=cabezas),
    "softmax": lambda d, cabezas=1, **kw: AtencionSoftmax(d, cabezas=cabezas),
}


def crear_modelo(tipo, vocab, d=64, capas=1, seed=0, cabezas=1, max_len=512):
    """Modelo mínimo con la misma estructura para todos los tipos; solo cambia el mezclador.
    Posicional aprendida (max_len) solo para "lineal" y "softmax"; las recurrentes ya saben el orden."""
    torch.manual_seed(seed)
    usa_pos = tipo in ("lineal", "softmax")
    return ModeloSecuencia(vocab, d, capas, lambda dd: MEZCLADORES[tipo](dd, cabezas=cabezas),
                           max_len=max_len if usa_pos else None)


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


# ---------------------------------------------------------------------------------------------- entrenar / evaluar
def _perdida(logits, lote):
    return F.cross_entropy(logits[lote.mascara], lote.y[lote.mascara])


@torch.no_grad()
def evaluar(modelo, lote):
    modelo.eval()
    logits = modelo(lote.x)
    pred = logits.argmax(-1)
    bien = (pred == lote.y) | ~lote.mascara
    acc_token = ((pred == lote.y) & lote.mascara).sum().item() / lote.mascara.sum().item()
    modelo.train()
    return dict(perdida=_perdida(logits, lote).item(), acc_token=acc_token,
                acc_secuencia=bien.all(-1).float().mean().item())


def entrenar(modelo, generar, pasos=500, batch=64, lr=3e-3, clip=1.0, seed=0, cada=100, n_eval=512, verbose=False):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.0)
    lote_eval = generar(n_eval, seed=999_999 + seed)
    historia = []
    modelo.train()
    for paso in range(1, pasos + 1):
        lote = generar(batch, seed=seed * 100003 + paso)
        perdida = _perdida(modelo(lote.x), lote)
        opt.zero_grad()
        perdida.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), clip)
        opt.step()
        if paso % cada == 0 or paso == pasos:
            r = dict(paso=paso, **evaluar(modelo, lote_eval))
            historia.append(r)
            if verbose:
                print(f"paso {paso:5d}  pérdida {r['perdida']:.3f}  acc token {r['acc_token']:.3f}  "
                      f"acc secuencia {r['acc_secuencia']:.3f}", flush=True)
    return historia
