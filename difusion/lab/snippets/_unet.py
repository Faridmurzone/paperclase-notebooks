"""Redes de la serie «Difusión desde cero», compartidas por ep04–ep10. Dueño: el agente de ep01–ep05.

Las dos redes reciben (x_t, t) y devuelven un tensor de la MISMA forma que x_t: la predicción del ruido ε.

    emb_tiempo(t, dim)                 -> (B, dim). Time embedding sinusoidal (como el positional encoding del
                                          Transformer): mitad senos, mitad cosenos, frecuencias 1/10000^(i/(dim/2−1)).
    MLP2D(oculto=128, dim_t=32, capas=3)
        forward(x (B, 2), t (B,))      -> (B, 2). Para la distribución 2D de juguete.
    UNetChica(canales=1, base=32, dim_t=128, n_clases=None, skips=True, usar_t=True)
        forward(x (B, C, H, W), t (B,), y=None) -> (B, C, H, W). H y W divisibles por 4 (8×8 dígitos, 32×32 CIFAR,
                                          latentes 8×8). Dos niveles de bajada (H → H/2 → H/4) y dos de subida.
        n_clases: si no es None, agrega nn.Embedding(n_clases + 1, dim_t) que se SUMA al time embedding.
                  El índice n_clases es la «clase vacía» (sin condición): y=None usa esa. Para classifier-free
                  guidance se entrena reemplazando y por n_clases con probabilidad p (p. ej. 0,1).
        skips=False: en vez de concatenar la skip connection se concatenan ceros (mismos parámetros: sirve para
                  comparar con y sin skips de forma justa). usar_t=False: el time embedding se reemplaza por ceros.
    Notas: emb_tiempo espera t en la escala 1..1000 (enteros del schedule); si usás t ∈ [0, 1] (flow matching),
    multiplicalo por 1000 antes. `base` tiene que ser múltiplo de 8 (GroupNorm de 8 grupos).
    contar(modelo)                     -> cantidad de parámetros entrenables
    guardar_modelo(modelo, ruta, **meta) / cargar_modelo(ruta, dispositivo="cpu") -> (modelo en eval, meta)
        El archivo guarda la clase, los argumentos del constructor, el state_dict y `meta` (p. ej. T, tipo de schedule,
        historia de la pérdida). cargar_modelo reconstruye la red sin que el snippet tenga que repetir la config.

Uso:
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _unet import UNetChica, MLP2D, emb_tiempo, cargar_modelo
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def emb_tiempo(t, dim):
    """t: (B,) enteros o floats → (B, dim): [sin(t·w_0) … sin(t·w_{k−1}), cos(t·w_0) … cos(t·w_{k−1})], k = dim/2."""
    k = dim // 2
    w = torch.exp(-math.log(10000) * torch.arange(k, device=t.device, dtype=torch.float32) / (k - 1))
    a = t.float()[:, None] * w[None, :]
    return torch.cat([a.sin(), a.cos()], dim=1)


# ---------------------------------------------------------------- 2D
class MLP2D(nn.Module):
    def __init__(self, oculto=128, dim_t=32, capas=3):
        super().__init__()
        self.args = dict(oculto=oculto, dim_t=dim_t, capas=capas)
        self.dim_t = dim_t
        self.t_mlp = nn.Sequential(nn.Linear(dim_t, oculto), nn.SiLU(), nn.Linear(oculto, oculto))
        self.entrada = nn.Linear(2, oculto)
        self.capas = nn.ModuleList([nn.Linear(oculto, oculto) for _ in range(capas)])
        self.salida = nn.Linear(oculto, 2)

    def forward(self, x, t):
        e = self.t_mlp(emb_tiempo(t, self.dim_t))
        h = self.entrada(x)
        for lin in self.capas:
            h = h + lin(F.silu(h + e))
        return self.salida(F.silu(h))


# ---------------------------------------------------------------- U-Net
class BloqueRes(nn.Module):
    """GroupNorm → SiLU → conv 3×3 → (+ embedding de tiempo) → GroupNorm → SiLU → conv 3×3, más la conexión residual."""

    def __init__(self, cin, cout, dim_e):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(dim_e, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.atajo = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(e)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.atajo(x)


class UNetChica(nn.Module):
    def __init__(self, canales=1, base=32, dim_t=128, n_clases=None, skips=True, usar_t=True):
        super().__init__()
        self.args = dict(canales=canales, base=base, dim_t=dim_t, n_clases=n_clases, skips=skips, usar_t=usar_t)
        self.base, self.dim_t, self.n_clases, self.skips, self.usar_t = base, dim_t, n_clases, skips, usar_t
        b = base
        self.t_mlp = nn.Sequential(nn.Linear(b, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))
        self.clase = nn.Embedding(n_clases + 1, dim_t) if n_clases is not None else None
        self.entrada = nn.Conv2d(canales, b, 3, padding=1)
        self.baja1 = BloqueRes(b, b, dim_t)                       # H × H
        self.reduce1 = nn.Conv2d(b, b, 3, stride=2, padding=1)    # → H/2
        self.baja2 = BloqueRes(b, 2 * b, dim_t)                   # H/2
        self.reduce2 = nn.Conv2d(2 * b, 2 * b, 3, stride=2, padding=1)  # → H/4
        self.medio = BloqueRes(2 * b, 2 * b, dim_t)               # H/4: el cuello de botella
        self.sube2 = BloqueRes(4 * b, 2 * b, dim_t)               # H/2, después de concatenar la skip de baja2
        self.sube1 = BloqueRes(3 * b, b, dim_t)                   # H, después de concatenar la skip de baja1
        self.salida = nn.Sequential(nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, canales, 3, padding=1))

    def _unir(self, h, skip):
        return torch.cat([h, skip if self.skips else torch.zeros_like(skip)], dim=1)

    def forward(self, x, t, y=None):
        e = self.t_mlp(emb_tiempo(t, self.base))
        if not self.usar_t:
            e = torch.zeros_like(e)
        if self.clase is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.n_clases, device=x.device, dtype=torch.long)
            e = e + self.clase(y)
        h0 = self.baja1(self.entrada(x), e)                       # (B, b, H, W)
        h1 = self.baja2(self.reduce1(h0), e)                      # (B, 2b, H/2, W/2)
        h = self.medio(self.reduce2(h1), e)                       # (B, 2b, H/4, W/4)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.sube2(self._unir(h, h1), e)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.sube1(self._unir(h, h0), e)
        return self.salida(h)


# ---------------------------------------------------------------- utilidades
_CLASES = {"MLP2D": MLP2D, "UNetChica": UNetChica}


def contar(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def guardar_modelo(modelo, ruta, **meta):
    torch.save({"clase": type(modelo).__name__, "args": modelo.args,
                "estado": {k: v.detach().cpu() for k, v in modelo.state_dict().items()}, "meta": meta}, ruta)


def cargar_modelo(ruta, dispositivo="cpu"):
    d = torch.load(ruta, map_location="cpu", weights_only=True)
    m = _CLASES[d["clase"]](**d["args"])
    m.load_state_dict(d["estado"])
    return m.to(dispositivo).eval(), d["meta"]
