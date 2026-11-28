"""Datos compartidos por los snippets de «Difusión desde cero» (ep01–ep10). Dueño: el agente de ep01–ep05.

Tres fuentes, todas offline:
  1. Una distribución 2D de juguete: el «swiss roll» (rollo suizo) en el plano, el ejemplo clásico del paper de
     Sohl-Dickstein et al. 2015. Escalado para quedar más o menos en [-1, 1.5] en cada eje.
  2. Dígitos escritos a mano de scikit-learn (load_digits): 1.797 imágenes de 8 × 8, valores enteros 0..16,
     llevados a [-1, 1] (0 → -1 = fondo, 16 → +1 = tinta). Es la escala habitual para difusión.
  3. CIFAR-10 desde ~/Movies/datos-comunes/cifar-10-batches-py (pickles originales de Python), 32 × 32 × 3,
     llevado a [-1, 1]. Se lee con un Unpickler restringido (un pickle arbitrario puede ejecutar código).

Uso desde un snippet (correr_snippets.py corre con `python -I`, que NO agrega la carpeta del script a sys.path):

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _datos import rollo2d, digitos, cifar, ruta_lab

API (estable: no cambiar firmas sin avisar al otro agente):
    rollo2d(n=2000, semilla=0, ruido=0.5)  -> tensor float32 (n, 2)
    digitos()                              -> (X float32 (1797, 1, 8, 8) en [-1, 1], y int64 (1797,))
    a_digito(x)                            -> inversa: [-1, 1] → 0..16 (float), para imprimir
    cifar(parte="train", n=None)           -> (X float32 (N, 3, 32, 32) en [-1, 1], y int64 (N,))
    CLASES_CIFAR                           -> 10 nombres en castellano, orden de las etiquetas
    ruta_lab(*partes)                      -> ruta dentro de lab/ (p. ej. ruta_lab("datos", "ddpm_digitos.pt"))
    dispositivo()                          -> "mps" si está, si no "cpu" (para entrenar en lab/preparar_*.py)

Para las figuras del video (visual `matriz` con pixeles=True, gris=True):
    a_lista(img, dec=2)                    -> (H, W) tensor → lista de listas de floats redondeados
    mosaico(imgs, por_fila, gap=1, fondo=None, dec=2)
                                           -> lista de (H, W) → una sola matriz con separadores (valor `fondo`;
                                              por defecto el mínimo global, que en gris se ve negro)
    guardar_fig(nombre, obj)               -> escribe lab/datos/figs/<nombre> (json) para que lo lea episodios/epNN.py
"""
import json
import os
import pickle

import numpy as np
import torch

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIFAR_DIR = os.path.expanduser("~/Movies/datos-comunes/cifar-10-batches-py")
CLASES_CIFAR = ["avión", "auto", "pájaro", "gato", "ciervo", "perro", "rana", "caballo", "barco", "camión"]


def ruta_lab(*partes):
    return os.path.join(LAB, *partes)


def dispositivo():
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- 2D
def rollo2d(n=2000, semilla=0, ruido=0.5):
    """Swiss roll en 2D (columnas x, z de make_swiss_roll), dividido por 10."""
    from sklearn.datasets import make_swiss_roll
    X, _ = make_swiss_roll(n_samples=n, noise=ruido, random_state=semilla)
    return torch.tensor(X[:, [0, 2]] / 10.0, dtype=torch.float32)


# ---------------------------------------------------------------- dígitos 8 × 8
def digitos():
    """load_digits: (1797, 1, 8, 8) float32 en [-1, 1] y etiquetas 0..9."""
    from sklearn.datasets import load_digits
    d = load_digits()
    X = torch.tensor(d.images, dtype=torch.float32).unsqueeze(1) / 8.0 - 1.0
    return X, torch.tensor(d.target, dtype=torch.int64)


def a_digito(x):
    return (x + 1.0) * 8.0


# ---------------------------------------------------------------- CIFAR-10
class _Seguro(pickle.Unpickler):
    PERMITIDOS = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                  ("numpy", "ndarray"), ("numpy", "dtype"),
                  ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.PERMITIDOS:
            raise pickle.UnpicklingError(f"tipo no permitido en el pickle de CIFAR: {module}.{name}")
        return super().find_class(module, name)


def _leer(nombre):
    with open(os.path.join(CIFAR_DIR, nombre), "rb") as fh:
        return _Seguro(fh, encoding="bytes").load()


def cifar(parte="train", n=None):
    """(X, y): X float32 (N, 3, 32, 32) en [-1, 1]; y int64. parte = "train" (50.000) | "test" (10.000)."""
    archivos = [f"data_batch_{i}" for i in range(1, 6)] if parte == "train" else ["test_batch"]
    xs, ys = [], []
    for a in archivos:
        d = _leer(a)
        xs.append(np.asarray(d[b"data"], dtype=np.uint8))
        ys.append(np.asarray(d[b"labels"], dtype=np.int64))
        if n is not None and sum(len(y) for y in ys) >= n:
            break
    X = np.concatenate(xs).reshape(-1, 3, 32, 32)
    y = np.concatenate(ys)
    if n is not None:
        X, y = X[:n], y[:n]
    return torch.from_numpy(X).float() / 127.5 - 1.0, torch.from_numpy(y)


# ---------------------------------------------------------------- figuras
def a_lista(img, dec=2):
    img = torch.as_tensor(img).detach().float().cpu()
    return [[round(float(v), dec) for v in fila] for fila in img]


def mosaico(imgs, por_fila, gap=1, fondo=None, dec=2):
    imgs = [torch.as_tensor(i).detach().float().cpu() for i in imgs]
    h, w = imgs[0].shape
    if fondo is None:
        fondo = min(float(i.min()) for i in imgs)
    ancho = por_fila * (w + gap) - gap
    out = []
    for i0 in range(0, len(imgs), por_fila):
        grupo = imgs[i0:i0 + por_fila]
        for r in range(h):
            fila = []
            for j, p in enumerate(grupo):
                fila += [round(float(v), dec) for v in p[r]]
                if j < por_fila - 1:
                    fila += [round(fondo, dec)] * gap
            fila += [round(fondo, dec)] * (ancho - len(fila))
            out.append(fila)
        if i0 + por_fila < len(imgs):
            out += [[round(fondo, dec)] * ancho for _ in range(gap)]
    return out


def guardar_fig(nombre, obj):
    os.makedirs(ruta_lab("datos", "figs"), exist_ok=True)
    json.dump(obj, open(ruta_lab("datos", "figs", nombre), "w"))
