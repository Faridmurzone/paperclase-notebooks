import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import modelo, prompt
from _qwen import generar
from _aritmetica import generar_problemas, recompensa, extraer_respuesta
tok, m = modelo()
p = generar_problemas(6, semilla=42, nivel=1)[0]
# >>>
G = 8
salidas = generar([prompt(tok, p)], n=G, temperatura=0.7,
                  max_nuevos=200, semilla=2, model=m, tok=tok)[0]
r = torch.tensor([recompensa(s, p["respuesta"]) for s in salidas])
A = (r - r.mean()) / (r.std() + 1e-4)
for s, ri, ai in zip(salidas, r, A):      # una fila por respuesta
    dice = extraer_respuesta(s, estricto=False)
    print(f"dice {str(dice):>4}   r = {ri:.1f}   A = {ai:+.2f}")
# <<<
