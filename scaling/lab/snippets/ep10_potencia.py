import numpy as np

# >>>
L = 27                                  # bytes de una línea típica
for p in [0.80, 0.90, 0.95, 0.98, 0.99]:
    # acertar la línea entera = acertar los L bytes seguidos
    print(f"acierto por byte {p:.0%} → línea entera {p ** L:6.1%}")
# <<<
