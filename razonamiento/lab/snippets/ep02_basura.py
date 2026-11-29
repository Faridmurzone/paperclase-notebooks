import json, os, re, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _aritmetica import extraer_respuesta
datos = json.load(open(os.path.join(AQUI, "..", "datos", "ep02_muestras.json")))
# >>>
def raro(texto):                     # ¿hay letras que no son del alfabeto latino?
    return bool(re.search(r"[^\x00-\x7FáéíóúñüÁÉÍÓÚÑÜ¿¡°×·–—…“”‘’]", texto))

for cfg in ["T1.0_p1.0", "T1.0_p0.9"]:      # misma temperatura, con y sin top-p
    m = [(x["texto"], f["respuesta"])
         for f in datos[cfg]["filas"] for x in f["muestras"][:8]]
    acierto = sum(extraer_respuesta(t, estricto=False) == c for t, c in m)
    print(f"{cfg}: acierto {acierto / len(m):.0%},"
          f" raras {sum(raro(t) for t, _ in m) / len(m):.0%}")
ejemplo = next(x["texto"] for f in datos["T1.0_p1.0"]["filas"]
               for x in f["muestras"] if raro(x["texto"]))
print("una muestra sin top-p, el final:")
print("  …" + ejemplo[-40:].replace("\n", " "))
# <<<
