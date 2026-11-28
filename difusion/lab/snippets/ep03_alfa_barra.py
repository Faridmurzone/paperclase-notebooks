import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig
from _ruido import Ruido

# >>>
R = Ruido(1000, "lineal")
ab = R.alfa_barra                      # largo 1001, ab[0] = 1
for t in (1, 100, 250, 500, 750, 1000):
    print(f"t = {t:4d}: ᾱ = {ab[t]:.4f} · SNR = {ab[t] / (1 - ab[t]):.3g}")
mitad = int((ab < 0.5).nonzero()[0])
casi0 = int((ab < 0.01).nonzero()[0])
print(f"ᾱ < 0,5 desde t = {mitad} · ᾱ < 0,01 desde t = {casi0}")
# <<<
guardar_fig("ep03_alfa_barra.json", {
    "senal": [[t, round(float(ab[t].sqrt()), 4)] for t in range(0, 1001, 20)],
    "ruido": [[t, round(float((1 - ab[t]).sqrt()), 4)] for t in range(0, 1001, 20)]})
