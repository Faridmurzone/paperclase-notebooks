import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import leer
# >>>
lax = leer("ep10_eval.json")["laxo_k"]  # 32 problemas × 8 muestras, T = 0,7
print(f"{'':8}{'pass@1':>8}{'maj@8':>8}{'pass@8':>8}")
for cuando in ("antes", "despues"):
    m = lax[cuando]                      # extracción laxa: el último número
    print(f"{cuando:8}{m['pass_1']:8.0%}{m['maj_k']:8.0%}{m['pass_k']:8.0%}")
# <<<
