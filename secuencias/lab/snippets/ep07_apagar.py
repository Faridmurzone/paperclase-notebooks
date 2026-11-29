import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import Mamba
from _tareas import ModeloSecuencia, evaluar, tarea_copia_selectiva
torch.set_grad_enabled(False)
modelo = ModeloSecuencia(10, 32, 2, lambda d: Mamba(d, n_estado=16))     # el entrenado en preparar_ep07.py
modelo.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "..", "datos", "ep07_mamba_selectivo.pt")))
lote = tarea_copia_selectiva(256, n_datos=8, largo=64, n_simbolos=8, seed=12345)   # secuencias nuevas
original = Mamba.parametros_ssm
# >>>
def fijar(cual):            # Δ, B o C → su promedio: no mira el token
    def parametros(self, x):
        p = dict(zip("ΔBC", original(self, x)))
        if cual:
            p[cual] = p[cual].mean((0, 1), keepdim=True).expand_as(p[cual])
        return p["Δ"], p["B"], p["C"]
    Mamba.parametros_ssm = parametros

for cual in [None, "Δ", "B", "C"]:
    fijar(cual)
    acc = evaluar(modelo, lote)["acc_secuencia"]
    rotulo = "nada" if cual is None else cual + " fijo"
    print(f"{rotulo:7s} → acierto {acc:6.1%}")
# <<<
