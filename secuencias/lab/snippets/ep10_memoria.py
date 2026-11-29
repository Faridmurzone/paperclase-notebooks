import json
import os
AQUI = os.path.dirname(os.path.abspath(__file__))
# >>>
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep10_medidas.json")))
M = {f["largo"]: f for f in R["modelos"]["Mamba 130M"]["velocidad"]}
P = {f["largo"]: f for f in R["modelos"]["Pythia 160M"]["velocidad"]}
mb = lambda f: f"{f['bytes_cache'] / 2**20:6.1f}" if f else "     —"
ms = lambda f: f"{f['ms_por_token']:5.1f}" if f else "    —"
print("tokens  MB(M)  MB(P)  ms(M) ms(P)")
for L in sorted(M):                    # medido en preparar_ep10.py
    print(f"{L:6d} {mb(M[L])} {mb(P.get(L))} {ms(M[L])} {ms(P.get(L))}")
# <<<
