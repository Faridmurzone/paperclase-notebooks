import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico
from _ruido import Ruido

# >>>
lin = Ruido(1000, "lineal")
cos = Ruido(1000, "coseno")             # s = 0,008; β ≤ 0,999
for t in (100, 250, 500, 750, 900):
    print(f"t = {t}: ᾱ lineal {lin.alfa_barra[t]:.3f}"
          f" · coseno {cos.alfa_barra[t]:.3f}")
for nombre, R in (("lineal", lin), ("coseno", cos)):
    casi_ruido = (R.alfa_barra[1:] < 0.01).float().mean()
    print(f"{nombre}: pasos con ᾱ < 0,01: {casi_ruido:.0%}")
print(f"β_1 coseno {cos.beta[1]:.1e} · β_1000 {cos.beta[1000]:.3f}")
# <<<
X, _ = digitos()
pan = []
for R in (lin, cos):
    torch.manual_seed(4)
    for t in (100, 250, 500, 750, 900):
        pan.append(R.q_sample(X[3:4], torch.tensor([t]))[0][0, 0].clamp(-1, 1))
guardar_fig("ep03_coseno.json", {
    "lin": [[t, round(float(lin.alfa_barra[t]), 4)] for t in range(0, 1001, 20)],
    "cos": [[t, round(float(cos.alfa_barra[t]), 4)] for t in range(0, 1001, 20)],
    "m": mosaico(pan, por_fila=5, fondo=-1.5)})
