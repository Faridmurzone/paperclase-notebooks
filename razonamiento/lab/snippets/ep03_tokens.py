import json, os
AQUI = os.path.dirname(os.path.abspath(__file__))
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep02_muestras.json")))["T1.0_p0.9"]["filas"]
maj = json.load(open(os.path.join(AQUI, "..", "datos", "ep03_maj_at_k.json")))
# >>>
tokens = [m["n_tokens"] for f in datos for m in f["muestras"]]
T = sum(tokens) / len(tokens)                 # tokens por cadena
por_token = 2 * 494e6                         # ≈ 2N operaciones
for k, acierto in maj["maj"]["T1.0_p0.9"]:
    costo = k * T * por_token / 1e12          # en billones de operaciones
    print(f"k={k:2d}  {k * T:5.0f} tokens  {costo:5.2f} TFLOPs  acierto {acierto:.2f}")
# <<<
