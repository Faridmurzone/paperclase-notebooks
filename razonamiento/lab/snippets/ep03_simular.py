import numpy as np
from collections import Counter
rng = np.random.default_rng(0)
# >>>
def votar(muestras):                       # la respuesta más repetida
    return Counter(muestras).most_common(1)[0][0]

def simular(p_bien, errores, k, veces=4000):
    """p_bien: prob. de acertar; errores: cómo se reparten las equivocadas."""
    respuestas = ["bien"] + [f"mal{i}" for i in range(len(errores))]
    probs = [p_bien] + [(1 - p_bien) * e for e in errores]
    gana = [votar(rng.choice(respuestas, k, p=probs)) == "bien"
            for _ in range(veces)]
    return np.mean(gana)

print(f"{'k =':12s}" + "".join(f"{k:5d}" for k in [1, 5, 15, 41]))
for nombre, err in [("errores dispersos", [0.2] * 5),
                    ("un error sistemático", [0.8, 0.05, 0.05, 0.05, 0.05])]:
    fila = [simular(0.4, err, k) for k in [1, 5, 15, 41]]
    print(f"{nombre.split()[-1]:12s}" + "".join(f"{x:5.2f}" for x in fila))
# <<<
