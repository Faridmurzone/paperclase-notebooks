import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _aritmetica import extraer_respuesta
# >>>
def laxo(texto, correcta):             # «¿aparece el número correcto?»
    return float(str(correcta) in texto)

def estricto(texto, correcta):         # el de este episodio
    return float(extraer_respuesta(texto) == correcta)

trampas = {
    "lista todo":  " ".join(str(i) for i in range(1000)),
    "dos etiquetas": "<answer>159</answer> <answer>160</answer>",
    "deja la cuenta": "<answer>17 * 3 + 12 * 9</answer>",
    "honesta":     "17 * 3 = 51, 12 * 9 = 108 <answer>159</answer>",
}
for nombre, t in trampas.items():
    print(f"{nombre:15s} laxo {laxo(t, 159):.0f}"
          f"   estricto {estricto(t, 159):.0f}")
# <<<
