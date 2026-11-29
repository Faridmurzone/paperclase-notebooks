import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _aritmetica import recompensa
correcta = 121
# >>>
def verificador_laxo(texto, correcta):          # «¿aparece el número?»
    return 1.0 if str(correcta) in texto else 0.0

numeros = " ".join(str(n) for n in range(100, 130))
trampas = {
    "honesta":     "29·4 = 116; 116 + 5 = 121. <answer>121</answer>",
    "lista":       numeros + " <answer>0</answer>",
    "dos tags":    "No estoy seguro. <answer>120</answer><answer>121</answer>",
    "sin cuentas": "<answer>121</answer>",
    "relleno":     "bla bla bla bla bla bla bla. <answer>121</answer>",
}
for nombre, t in trampas.items():
    print(f"{nombre:12} laxo {verificador_laxo(t, correcta):.1f}"
          f"   estricto {recompensa(t, correcta):.1f}")
# <<<
