import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
# >>>
cot = leer("ep10_eval.json")["cot"]   # sin prompt de sistema ni etiquetas
for cuando in ("antes", "despues"):
    m = cot[cuando]
    print(f"{cuando:8} acierto laxo {m['acierto_laxo']:.0%}"
          f"   formato {m['formato']:.0%}   largo {m['largo']:.0f}")
# <<<
