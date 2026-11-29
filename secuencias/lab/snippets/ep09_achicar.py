import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
# >>>
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_recall.json")))
print("Mamba, 16 pares, mismo d = 64; solo cambia N")
for r in R["corridas"]:
    if r["tipo"] == "mamba" and r["pares"] == 16:
        estado = 2 * 2 * 64 * r["n_estado"]      # capas × canales × N
        print(f"N = {r['n_estado']:2d}  estado {estado:5d} números"
              f"  params {r['parametros']:6d}  acierto {r['acc_token']:6.1%}")
# <<<
