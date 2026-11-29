"""Helpers propios de ep06–ep10 (dueño: agente de ep06–ep10). Se apoya en _escala.py sin modificarlo.

- Ajustes: `ajustar_potencia(x, y)` (recta en log-log), `ajustar_potencia_E(x, y)` (L = E + A·x^−α),
  `parabola_log(N, L)` (parábola en log10 N y su mínimo).
- Envolvente: `envolvente(corridas)` (loss mínima alcanzada por cualquier tamaño hasta cada nivel de FLOPs).
- Ejemplos de «completar la línea» (ep10): `ejemplos_linea()`, líneas de código del split de validación
  (sin comentarios, sin «@», 8–40 bytes) con los 88 bytes previos como contexto.
- Lectura de resultados: `leer(nombre)` / `guardar(nombre, obj)` en lab/datos/.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E  # noqa: E402

DATOS = E.DATOS
CTX_LINEA = 88  # 88 + 40 − 1 ≤ 128 = n_ctx de los modelos chicos


def leer(nombre):
    return json.load(open(os.path.join(DATOS, nombre)))


def guardar(nombre, obj):
    tmp = os.path.join(DATOS, nombre + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, os.path.join(DATOS, nombre))


# ------------------------------------------------------------------------------------------------------- ajustes
def ajustar_potencia(x, y):
    """y = a·x^(−α)  ⇔  log y = log a − α log x. Devuelve (a, α)."""
    p = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(p[1])), float(-p[0])


def ajustar_potencia_E(x, y, E_grid=None):
    """L = E + A·x^(−α): para cada E de una grilla, recta en log-log sobre (L − E); se queda con el de menor error.
    Devuelve (E, A, α)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if E_grid is None:
        E_grid = np.linspace(0.0, y.min() * 0.999, 400)
    mejor = None
    for e in E_grid:
        a, al = ajustar_potencia(x, y - e)
        err = float(np.sum((np.log(e + a * x ** -al) - np.log(y)) ** 2))
        if mejor is None or err < mejor[0]:
            mejor = (err, float(e), a, al)
    return mejor[1], mejor[2], mejor[3]


def parabola_log(N, L):
    """L ≈ c₂·u² + c₁·u + c₀ con u = log10 N. Devuelve (coefs, N del mínimo, L del mínimo)."""
    u = np.log10(np.asarray(N, float))
    c = np.polyfit(u, np.asarray(L, float), 2)
    u_min = -c[1] / (2 * c[0])
    return c, float(10 ** u_min), float(np.polyval(c, u_min))


def envolvente(corridas, xs):
    """Para cada nivel de FLOPs en xs: la menor loss de validación que alcanzó cualquier corrida con ≤ esos FLOPs,
    y qué corrida la alcanzó (índice). Interpola cada curva en log-log entre checkpoints; una corrida que ya terminó
    cuenta con su loss final (con más compute siempre podés quedarte con ese modelo)."""
    curvas = []
    for r in corridas:
        pts = [(p["flops"], p["loss_val"]) for p in r["curva"] if p["flops"] > 0]
        f, l = np.log(np.array(pts)).T
        curvas.append((f, l))
    best, quien = [], []
    for x in xs:
        lx = math.log(x)
        cand = [(math.exp(np.interp(lx, f, l)), i) for i, (f, l) in enumerate(curvas) if f[0] <= lx]
        if not cand:
            best.append(None)
            quien.append(None)
            continue
        v, i = min(cand)
        best.append(v)
        quien.append(i)
    return best, quien


# ----------------------------------------------------------------------------------------- completar la línea
def ejemplos_linea(n=300, semilla=0):
    """Líneas de código del split de validación: (contexto de 88 bytes, línea objetivo con su '\\n').
    Se descartan comentarios, líneas con '@' (correos de los encabezados), no ASCII, y líneas de < 8 o > 40 bytes."""
    _, va = E.cargar_splits()
    b = va.tobytes()
    cand, ini = [], 0
    while True:
        fin = b.find(b"\n", ini)
        if fin < 0:
            break
        linea = b[ini:fin + 1]
        s = linea.strip()
        if (ini >= CTX_LINEA and 8 <= len(linea) <= 40 and s and not s.startswith(b"#") and b"@" not in linea
                and all(c < 128 for c in b[ini - CTX_LINEA:fin + 1]) and not s.startswith((b'"', b"'"))):
            cand.append((ini, fin + 1))
        ini = fin + 1
    g = np.random.default_rng(semilla)
    elegidos = sorted(g.choice(len(cand), size=min(n, len(cand)), replace=False))
    return [(b[cand[k][0] - CTX_LINEA:cand[k][0]], b[cand[k][0]:cand[k][1]]) for k in elegidos]


def optimo_isoflop(filas, C, con_embeddings=False):
    """N óptimo de una curva IsoFLOP (lab/datos/ep07_isoflop.json): parábola en log10 N sobre los 5 puntos alrededor
    del mínimo medido. Con con_embeddings, N suma la tabla de embeddings ((256 + 128)·d)."""
    iso = [f for f in filas if f["C"] == C]
    N = np.array([f["N"] + (384 * f["d_model"] if con_embeddings else 0) for f in iso], float)
    L = np.array([f["loss_val"] for f in iso])
    k = int(L.argmin())
    cerca = slice(max(0, k - 2), k + 3)
    _, n_opt, _ = parabola_log(N[cerca], L[cerca])
    return n_opt


def pasos_hasta(curva, objetivo):
    """Primer paso (interpolado en log de pasos) en que la loss de validación de una curva baja de `objetivo`."""
    for a, b in zip(curva, curva[1:]):
        if a["paso"] > 0 and b["loss_val"] <= objetivo < a["loss_val"]:
            la, lb = math.log(a["paso"]), math.log(b["paso"])
            return math.exp(la + (lb - la) * (a["loss_val"] - objetivo) / (a["loss_val"] - b["loss_val"]))
    return None
