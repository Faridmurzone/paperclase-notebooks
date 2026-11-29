import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E
import _cfg_ep04_05 as K

# >>>
# modelo fijo (N = 793 mil); siempre 9,6 M de bytes vistos; cambia cuántos son únicos
print("   únicos  epochs  final  mínimo  (paso del mínimo)")
for cfg in K.REPETIDOS:                       # lab/preparar_ep05.py
    r = E.corrida_mezclada(cfg)               # únicos: archivos al azar
    mejor = min(r["curva"], key=lambda p: p["loss_val"])
    epochs = cfg["tokens"] / cfg["unicos"]
    print(f"{cfg['unicos']:>9,} {epochs:>6.0f}  {r['loss_val']:.3f}  "
          f"{mejor['loss_val']:.3f}  ({mejor['paso']} de {r['pasos']})")
# <<<
