"""Noise schedules y el forward process de DDPM, compartidos por ep02–ep10. Dueño: el agente de ep01–ep05.

Convención de índices (igual que el paper de DDPM, Ho et al. 2020): t va de 1 a T. Los tensores tienen largo
T + 1 y la posición 0 representa «sin ruido»: beta[0] = 0, alfa[0] = 1, alfa_barra[0] = 1. Así x_t usa
alfa_barra[t] tal cual la fórmula, y al entrenar se sortea t entre 1 y T.

    beta[t]         varianza del ruido que se agrega en el paso t            (β_t)
    alfa[t]         1 − beta[t]                                              (α_t)
    alfa_barra[t]   producto de alfa[1..t]: cuánto de x_0 queda en x_t        (ᾱ_t)

Uso:
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _ruido import Ruido, betas_lineales, betas_coseno, q_sample

API (estable: no cambiar firmas sin avisar):
    betas_lineales(T=1000, b1=1e-4, bT=0.02)   -> tensor (T+1,) float64, beta[0] = 0. Valores de DDPM.
                                                  Ojo: b1 y bT NO se reescalan si T ≠ 1000 (pasalos a mano).
    betas_coseno(T=1000, s=0.008, max_beta=0.999)
                                               -> tensor (T+1,) float64. Schedule coseno de Nichol & Dhariwal 2021:
                                                  ᾱ_t = f(t)/f(0), f(t) = cos²(((t/T + s)/(1 + s))·π/2), β recortado a 0.999.
    q_sample(x0, t, alfa_barra, eps=None)      -> (x_t, eps). x_t = √ᾱ_t·x0 + √(1−ᾱ_t)·eps. t: tensor (B,) de enteros 1..T.
    Ruido(T=1000, tipo="lineal" | "coseno")    -> objeto con .T .beta .alfa .alfa_barra (float32) y:
        .q_sample(x0, t, eps=None)             -> (x_t, eps)
        .paso(x_prev, t, eps=None)             -> un solo paso del forward: √α_t·x_{t−1} + √β_t·eps
        .sortear_t(n, generador=None)          -> tensor (n,) de enteros uniformes en 1..T
        .alfa_barra_prev                       -> ᾱ_{t−1} (con ᾱ_0 = 1), útil para el proceso reverse
        .beta_tilde                            -> varianza de la posterior q(x_{t−1} | x_t, x_0): β_t·(1−ᾱ_{t−1})/(1−ᾱ_t)
"""
import math

import torch


def betas_lineales(T=1000, b1=1e-4, bT=0.02):
    b = torch.linspace(b1, bT, T, dtype=torch.float64)
    return torch.cat([torch.zeros(1, dtype=torch.float64), b])


def betas_coseno(T=1000, s=0.008, max_beta=0.999):
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2
    ab = f / f[0]
    b = (1 - ab[1:] / ab[:-1]).clamp(max=max_beta)
    return torch.cat([torch.zeros(1, dtype=torch.float64), b])


def _expandir(v, x):
    """v (B,) → (B, 1, 1, ...) para multiplicar contra x (B, ...)."""
    return v.reshape(-1, *([1] * (x.dim() - 1)))


def q_sample(x0, t, alfa_barra, eps=None):
    if eps is None:
        eps = torch.randn_like(x0)
    ab = _expandir(alfa_barra.to(x0.device, x0.dtype)[t], x0)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps, eps


class Ruido:
    def __init__(self, T=1000, tipo="lineal"):
        b = betas_lineales(T) if tipo == "lineal" else betas_coseno(T)
        a = 1 - b
        ab = torch.cumprod(a, 0)
        self.T, self.tipo = T, tipo
        self.beta, self.alfa, self.alfa_barra = b.float(), a.float(), ab.float()
        self.alfa_barra_prev = torch.cat([torch.ones(1), self.alfa_barra[:-1]])
        bt = b[1:] * (1 - ab[:-1]) / (1 - ab[1:])
        self.beta_tilde = torch.cat([torch.zeros(1, dtype=torch.float64), bt]).float()

    def q_sample(self, x0, t, eps=None):
        return q_sample(x0, t, self.alfa_barra, eps)

    def paso(self, x_prev, t, eps=None):
        if eps is None:
            eps = torch.randn_like(x_prev)
        a = _expandir(self.alfa.to(x_prev.device)[t], x_prev)
        b = _expandir(self.beta.to(x_prev.device)[t], x_prev)
        return a.sqrt() * x_prev + b.sqrt() * eps

    def sortear_t(self, n, generador=None):
        return torch.randint(1, self.T + 1, (n,), generator=generador)
