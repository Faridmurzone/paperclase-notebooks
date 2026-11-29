"""Módulo compartido de la serie «Secuencias sin atención»: state space models escritos a mano.

Dueño: agente de ep06–ep10. CONGELADO apenas lo usa un snippet: desde ahí solo se AGREGAN funciones; nunca se cambian
semántica ni defaults de lo que ya existe.

Uso desde un snippet (corren con `python -I`):

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _ssm import S4D, Mamba, scan_secuencial, scan_paralelo

Todas las capas siguen la interfaz de los mezcladores de _tareas.py: forward((B, T, d)) → (B, T, d), así que entran en
`ModeloSecuencia(vocab, d, capas, mezclador=lambda d: S4D(d))` sin tocar nada más.

DISCRETIZACIÓN (zero-order hold, ZOH). Sistema continuo h′ = A h + B x, y = C h, con A diagonal:
    Ā = exp(Δ·A)            B̄ = (exp(Δ·A) − 1) / A · B          (fórmula de S4D, Gu et al. 2022, §3.1)
    recurrencia:  hₜ = Ā hₜ₋₁ + B̄ xₜ,   yₜ = C hₜ (+ D xₜ)
    convolución:  y = K ∗ x,  Kₗ = C Āˡ B̄        (solo si Ā, B̄, C no cambian con t: sistema LTI)

  zoh(A, dt, B)                         → (Ā, B̄), elemento a elemento (A diagonal, real o complejo).
  hippo_legs(N)                         → (A, B) de HiPPO-LegS con el signo de S4: A_nk = −√(2n+1)√(2k+1) si n>k,
                                           −(n+1) si n=k, 0 si n<k;  B_n = √(2n+1).
  a_s4d(N, init="lin"|"inv"|"real")     → diagonal de A (N modos): S4D-Lin −½ + iπn, S4D-Inv −½ + i(N/π)(N/(2n+1) − 1),
                                           S4D-Real −(n+1).

S4D (Gu et al. 2022, A diagonal compleja, invariante en el tiempo):
  S4D(d, n_estado=16, dt_min=1e-3, dt_max=1e-1, init="lin", modo="fft")
      d canales independientes; cada uno con n_estado//2 modos complejos (= n_estado números reales de estado, porque cada
      modo trae su conjugado). Parámetros: log_dt (d), A (parte real en log + parte imaginaria), B (fijo en 1, como S4D),
      C complejo (d, n_estado//2), D (d). Después de la convolución: GELU y una Linear(d, d) que mezcla canales.
      .kernel(T)              → K real (d, T):  Kₗ = 2·Re(Σₙ Cₙ B̄ₙ Āₙˡ)   (el 2·Re suma cada modo con su conjugado)
      .forward(x, modo=None)  → modo "fft": y = irfft(rfft(x, 2T)·rfft(K, 2T))[:T];  modo "recurrente": loop
                                hₜ = Ā hₜ₋₁ + B̄ xₜ,  yₜ = 2·Re(C hₜ). Los dos modos dan lo mismo (verificado < 1e-4).
  conv_fft(x, K)          → convolución causal de (…, T) con (…, T) por FFT, con padding a 2T (sin efecto circular).

MAMBA (Gu y Dao 2023), bloque selectivo en torch puro, sin kernels:
  Mamba(d, n_estado=16, expand=2, d_conv=4, dt_rank=None, selectivo=True, modo_scan="paralelo")
      in_proj → (x, z) de expand·d canales cada uno; x pasa por una conv1d causal de largo d_conv (por canal) y SiLU;
      selectivo=True:  Δ = softplus(dt_proj(·) ) , B = Linear_N(x), C = Linear_N(x)   → cambian con cada token (Algorithm 2)
      selectivo=False: Δ, B, C son parámetros fijos (la misma capa, pero LTI: el control de la tarea de selective copying)
      A = −exp(A_log), real y diagonal, init S4D-Real −(n+1); D = 1.
      Ā = exp(Δ·A);  B̄·x = Δ·B·x  (la simplificación de Mamba para B̄);  hₜ = Āₜ ⊙ hₜ₋₁ + B̄ₜ xₜ;  yₜ = Cₜ·hₜ + D xₜ.
      salida = out_proj(y ⊙ SiLU(z)).  Estado por capa: expand·d × n_estado números.
  scan_selectivo(u, dt, A, B, C, D, modo="paralelo"|"secuencial") → y (B, T, di). Ambos modos dan lo mismo.

SCAN de la recurrencia lineal hₜ = aₜ hₜ₋₁ + bₜ (h₋₁ = 0), sobre la dimensión `dim` (default 1 = tiempo en (B, T, …)):
  combinar((a₁, b₁), (a₂, b₂)) = (a₁a₂, a₂b₁ + b₂)           operación asociativa (primero 1, después 2)
  scan_secuencial(a, b, dim=1)  → h, con un loop de T pasos.
  scan_paralelo(a, b, dim=1)    → h, Hillis-Steele: ⌈log₂ T⌉ pasos, cada uno vectorizado sobre todo t.
  scan_blelloch(a, b, dim=1)    → h, Blelloch (up-sweep + down-sweep): 2·log₂ T pasos, ~2T combinaciones en total.
  contar_combinaciones(T)       → dict(secuencial, hillis_steele, blelloch, pasos_hs, pasos_blelloch): cuántas veces se llama
                                  a `combinar` y en cuántos pasos paralelos.
Todo corre en CPU (o en el device del tensor de entrada).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- discretización
def zoh(A, dt, B=1.0):
    """Zero-order hold para A diagonal (elemento a elemento): Ā = exp(ΔA), B̄ = (exp(ΔA) − 1)/A · B."""
    dA = dt * A
    Ab = torch.exp(dA)
    Bb = (Ab - 1) / A * B
    return Ab, Bb


def hippo_legs(N):
    """HiPPO-LegS con el signo de S4 (ec. 2 de Gu et al. 2021): devuelve (A (N×N), B (N))."""
    n = torch.arange(N, dtype=torch.float64)
    r = torch.sqrt(2 * n + 1)
    A = -(r[:, None] * r[None, :]).tril(-1) - torch.diag(n + 1)
    return A, r.clone()


def a_s4d(N, init="lin"):
    """Diagonal de A para S4D (N modos)."""
    n = torch.arange(N, dtype=torch.float32)
    medio = torch.full((N,), -0.5, dtype=torch.float32)
    if init == "lin":
        return torch.complex(medio, math.pi * n)
    if init == "inv":
        return torch.complex(medio, (N / math.pi) * (N / (2 * n + 1) - 1))
    if init == "real":
        return torch.complex(-(n + 1), torch.zeros(N, dtype=torch.float32))
    raise ValueError(init)


def conv_fft(x, K):
    """Convolución causal y[t] = Σ_{l≤t} K[l]·x[t−l], por FFT. x, K: (…, T). Padding a 2T: sin efecto circular."""
    T = x.shape[-1]
    n = 2 * T
    return torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(K, n=n), n=n)[..., :T]


# ---------------------------------------------------------------------------------------------- S4D
class S4D(nn.Module):
    """S4D: d canales, cada uno un SSM diagonal complejo de n_estado//2 modos (n_estado números reales de estado)."""

    def __init__(self, d, n_estado=16, dt_min=1e-3, dt_max=1e-1, init="lin", modo="fft"):
        super().__init__()
        self.d, self.m, self.modo = d, n_estado // 2, modo
        self.log_dt = nn.Parameter(torch.rand(d) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        A = a_s4d(self.m, init).repeat(d, 1)                                   # (d, m) complejo
        self.log_A_real = nn.Parameter(torch.log(-A.real))
        self.A_imag = nn.Parameter(A.imag.clone())
        self.C = nn.Parameter(torch.view_as_real(torch.randn(d, self.m, dtype=torch.cfloat) * 0.5 ** 0.5))
        self.D = nn.Parameter(torch.randn(d))
        self.salida = nn.Linear(d, d)

    def discretizar(self):
        A = torch.complex(-torch.exp(self.log_A_real), self.A_imag)            # (d, m)
        dt = torch.exp(self.log_dt)[:, None]
        Ab, Bb = zoh(A, dt, 1.0)                                               # B = 1 (como S4D)
        return Ab, Bb, torch.view_as_complex(self.C)

    def kernel(self, T):
        """Kₗ = 2·Re(Σₙ Cₙ B̄ₙ Āₙˡ), l = 0..T−1 → (d, T)."""
        Ab, Bb, C = self.discretizar()
        potencias = torch.exp(torch.log(Ab)[..., None] * torch.arange(T, device=Ab.device))  # Āˡ: (d, m, T)
        return 2 * torch.einsum("dm,dmt->dt", C * Bb, potencias).real

    def ssm(self, u, modo=None):
        """u: (B, d, T) → y: (B, d, T), sin D ni mezcla de canales."""
        modo = modo or self.modo
        T = u.shape[-1]
        if modo == "fft":
            return conv_fft(u, self.kernel(T))
        Ab, Bb, C = self.discretizar()
        h = torch.zeros(u.shape[0], self.d, self.m, dtype=torch.cfloat, device=u.device)
        ys = []
        for t in range(T):
            h = Ab * h + Bb * u[:, :, t, None]                                 # hₜ = Ā hₜ₋₁ + B̄ xₜ
            ys.append(2 * (C * h).sum(-1).real)                                # yₜ = 2·Re(C hₜ)
        return torch.stack(ys, dim=-1)

    def forward(self, x, modo=None):
        u = x.transpose(1, 2)                                                  # (B, d, T)
        y = self.ssm(u, modo) + self.D[:, None] * u
        return self.salida(F.gelu(y).transpose(1, 2))


# ---------------------------------------------------------------------------------------------- scan
def combinar(izq, der):
    """(a₁, b₁) seguido de (a₂, b₂): h ↦ a₂(a₁h + b₁) + b₂ = (a₁a₂)h + (a₂b₁ + b₂)."""
    a1, b1 = izq
    a2, b2 = der
    return a1 * a2, a2 * b1 + b2


def scan_secuencial(a, b, dim=1):
    a, b = a.movedim(dim, 0), b.movedim(dim, 0)
    h = torch.zeros_like(b[0])
    hs = []
    for t in range(a.shape[0]):
        h = a[t] * h + b[t]
        hs.append(h)
    return torch.stack(hs).movedim(0, dim)


def scan_paralelo(a, b, dim=1):
    """Hillis-Steele: en el paso k, cada t combina con t − 2ᵏ. Después de ⌈log₂ T⌉ pasos, b[t] = hₜ."""
    a, b = a.movedim(dim, 0), b.movedim(dim, 0)
    T, salto = a.shape[0], 1
    while salto < T:
        a_ant, b_ant = a[:-salto], b[:-salto]
        a_nuevo, b_nuevo = combinar((a_ant, b_ant), (a[salto:], b[salto:]))
        a = torch.cat([a[:salto], a_nuevo])
        b = torch.cat([b[:salto], b_nuevo])
        salto *= 2
    return b.movedim(0, dim)


def scan_blelloch(a, b, dim=1):
    """Blelloch (work-efficient): up-sweep arma sumas parciales en un árbol, down-sweep las reparte. Identidad = (1, 0)."""
    a, b = a.movedim(dim, 0), b.movedim(dim, 0)
    T = a.shape[0]
    P = 1 << max(0, (T - 1).bit_length())
    if P > T:                                                                  # padding con la identidad
        a = torch.cat([a, torch.ones((P - T,) + a.shape[1:], dtype=a.dtype, device=a.device)])
        b = torch.cat([b, torch.zeros((P - T,) + b.shape[1:], dtype=b.dtype, device=b.device)])
    A, B = list(a.unbind(0)), list(b.unbind(0))
    a0, b0 = list(A), list(B)
    salto = 1
    while salto < P:                                                           # up-sweep
        for i in range(2 * salto - 1, P, 2 * salto):
            A[i], B[i] = combinar((A[i - salto], B[i - salto]), (A[i], B[i]))
        salto *= 2
    A[P - 1], B[P - 1] = torch.ones_like(A[0]), torch.zeros_like(B[0])
    salto = P // 2
    while salto >= 1:                                                          # down-sweep
        for i in range(2 * salto - 1, P, 2 * salto):
            izq = (A[i - salto], B[i - salto])
            A[i - salto], B[i - salto] = A[i], B[i]
            A[i], B[i] = combinar((A[i], B[i]), izq)
        salto //= 2
    # scan exclusivo → inclusivo: combinar con el elemento propio
    h = [combinar((A[t], B[t]), (a0[t], b0[t]))[1] for t in range(T)]
    return torch.stack(h).movedim(0, dim)


def contar_combinaciones(T):
    pasos_hs = max(0, (T - 1).bit_length())
    hs = sum(T - (1 << k) for k in range(pasos_hs))
    P = 1 << pasos_hs
    return dict(secuencial=T - 1, hillis_steele=hs, blelloch=2 * (P - 1), pasos_hs=pasos_hs,
                pasos_blelloch=2 * pasos_hs)


# ---------------------------------------------------------------------------------------------- Mamba
def scan_selectivo(u, dt, A, B, C, D, modo="paralelo"):
    """u, dt: (Bt, T, di);  A: (di, N);  B, C: (Bt, T, N) o (di, N) si es LTI;  D: (di).
    Āₜ = exp(Δₜ A),  B̄ₜ xₜ = Δₜ Bₜ xₜ,  hₜ = Āₜ ⊙ hₜ₋₁ + B̄ₜ xₜ,  yₜ = Cₜ · hₜ + D xₜ."""
    dA = torch.exp(dt[..., None] * A)                                          # (Bt, T, di, N)
    Bx = B[:, :, None, :] if B.dim() == 3 else B
    dBu = dt[..., None] * Bx * u[..., None]                                    # (Bt, T, di, N)
    h = scan_paralelo(dA, dBu) if modo == "paralelo" else scan_secuencial(dA, dBu)
    Cx = C[:, :, None, :] if C.dim() == 3 else C
    return (h * Cx).sum(-1) + u * D


class Mamba(nn.Module):
    """Bloque Mamba en torch puro. selectivo=False deja Δ, B, C fijos (misma capa, pero LTI)."""

    def __init__(self, d, n_estado=16, expand=2, d_conv=4, dt_rank=None, selectivo=True, modo_scan="paralelo",
                 dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        di = expand * d
        self.di, self.N, self.selectivo, self.modo_scan = di, n_estado, selectivo, modo_scan
        self.dt_rank = dt_rank or math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        dt0 = torch.exp(torch.rand(di) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        sesgo_dt = dt0 + torch.log(-torch.expm1(-dt0))                         # softplus⁻¹(dt0)
        if selectivo:
            self.x_proj = nn.Linear(di, self.dt_rank + 2 * n_estado, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, di)
            with torch.no_grad():
                self.dt_proj.bias.copy_(sesgo_dt)
        else:
            self.sesgo_dt = nn.Parameter(sesgo_dt)
            self.B = nn.Parameter(torch.randn(di, n_estado) / math.sqrt(n_estado))
            self.C = nn.Parameter(torch.randn(di, n_estado) / math.sqrt(n_estado))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_estado + 1, dtype=torch.float32)).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d, bias=False)

    def parametros_ssm(self, x):
        """x: (Bt, T, di) ya convolucionado → (Δ, B, C). Selectivo: dependen de x. LTI: fijos."""
        if self.selectivo:
            dbc = self.x_proj(x)
            dt, B, C = dbc.split([self.dt_rank, self.N, self.N], dim=-1)
            return F.softplus(self.dt_proj(dt)), B, C
        dt = F.softplus(self.sesgo_dt).expand(x.shape[0], x.shape[1], self.di)
        return dt, self.B, self.C

    def forward(self, x, modo_scan=None):
        T = x.shape[1]
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, B, C = self.parametros_ssm(x)
        A = -torch.exp(self.A_log)
        y = scan_selectivo(x, dt, A, B, C, self.D, modo_scan or self.modo_scan)
        return self.out_proj(y * F.silu(z))
