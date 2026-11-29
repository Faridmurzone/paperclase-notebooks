import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
# >>>
n3 = leer("ep10_eval.json")["nivel3"]  # cuatro operaciones: nunca entrenado
for cuando in ("antes", "despues"):
    m = n3[cuando]
    print(f"{cuando:8} acierto {m['acierto']:.0%}",
          f"  laxo {m['acierto_laxo']:.0%}   formato {m['formato']:.0%}")
# <<<
