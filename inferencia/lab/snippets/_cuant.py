"""Quantization a mano, en torch puro (sin bitsandbytes). Módulo compartido de ep04–ep05 de «Inferencia eficiente».

CONGELADO apenas otro episodio lo importa: no cambiar firmas ni semántica; solo agregar funciones al final.

  cuantizar(W, bits, grupo=None, simetrico=True) → (q, s, z)
      W: matriz [salidas, entradas]. Se corta cada fila en grupos de `grupo` columnas (None = la fila entera).
      simétrico (absmax):  s = max|w| / (2^(b−1) − 1),  q = round(w / s) ∈ [−qmax, qmax],  z = 0
      asimétrico (zero-point): s = (max − min) / (2^b − 1),  z = round(−min / s),  q = round(w / s) + z ∈ [0, 2^b − 1]
      q sale como int16 (para no desbordar), s y z con forma [salidas, n_grupos, 1].
  decuantizar(q, s, z, forma) → W ≈ (q − z) · s
  empaquetar4(q_u) / desempaquetar4(p): dos números de 4 bits (0..15) en un byte, y de vuelta.
  LinealCuant(lineal, bits, grupo, simetrico): reemplazo de nn.Linear que guarda los enteros (empaquetados si bits ≤ 4)
      y las escalas en float16, y DECUANTIZA en cada forward (no hay kernels de enteros en la GPU de la Mac).
  cuantizar_modelo(model, bits, grupo, simetrico) → cantidad de capas reemplazadas (solo las nn.Linear de los bloques;
      embedding y lm_head quedan como están).
  bytes_modelo(model) → bytes reales de parámetros + buffers (lo que de verdad ocupa en memoria).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cuantizar(W, bits, grupo=None, simetrico=True):
    sal, ent = W.shape
    g = ent if grupo is None else grupo
    Wg = W.float().reshape(sal, ent // g, g)
    if simetrico:
        qmax = 2 ** (bits - 1) - 1
        s = (Wg.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-8)
        q = torch.clamp(torch.round(Wg / s), -qmax, qmax)
        z = torch.zeros_like(s)
    else:
        nmax = 2 ** bits - 1
        mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
        s = ((mx - mn) / nmax).clamp(min=1e-8)
        z = torch.round(-mn / s)
        q = torch.clamp(torch.round(Wg / s) + z, 0, nmax)
    return q.to(torch.int16), s, z


def decuantizar(q, s, z, forma):
    return ((q.float() - z) * s).reshape(forma)


def empaquetar4(q_u):
    """q_u: enteros 0..15 con cantidad par de columnas → uint8 con la mitad de columnas."""
    q_u = q_u.to(torch.uint8)
    return q_u[..., 0::2] | (q_u[..., 1::2] << 4)


def desempaquetar4(p):
    bajo, alto = p & 0x0F, p >> 4
    return torch.stack([bajo, alto], dim=-1).flatten(-2)


class LinealCuant(nn.Module):
    def __init__(self, lineal, bits, grupo=None, simetrico=True):
        super().__init__()
        W = lineal.weight.data
        self.forma, self.bits, self.simetrico = tuple(W.shape), bits, simetrico
        q, s, z = cuantizar(W, bits, grupo, simetrico)
        self.offset = 2 ** (bits - 1) if simetrico else 0          # para guardar sin signo
        q_u = (q + self.offset).reshape(W.shape[0], -1)
        if bits <= 4:
            self.register_buffer("q", empaquetar4(q_u))             # 2 pesos por byte
        else:
            self.register_buffer("q", q_u.to(torch.uint8))          # 1 peso por byte
        self.register_buffer("s", s.half())
        self.register_buffer("z", z.half() if not simetrico else torch.zeros(1, dtype=torch.half, device=W.device))
        self.bias = lineal.bias

    def peso(self):
        q_u = desempaquetar4(self.q) if self.bits <= 4 else self.q
        q = q_u.to(torch.float16).reshape(self.s.shape[0], self.s.shape[1], -1) - self.offset
        return ((q - self.z) * self.s).reshape(self.forma)

    def forward(self, x):
        return F.linear(x, self.peso().to(x.dtype), self.bias)


def cuantizar_modelo(model, bits, grupo=None, simetrico=True):
    n = 0
    for bloque in model.model.layers:
        for nombre, mod in list(bloque.named_modules()):
            if isinstance(mod, nn.Linear):
                padre = bloque.get_submodule(nombre.rsplit(".", 1)[0]) if "." in nombre else bloque
                setattr(padre, nombre.rsplit(".", 1)[-1], LinealCuant(mod, bits, grupo, simetrico))
                n += 1
    return n


def bytes_modelo(model):
    return (sum(p.numel() * p.element_size() for p in model.parameters())
            + sum(b.numel() * b.element_size() for b in model.buffers()))
