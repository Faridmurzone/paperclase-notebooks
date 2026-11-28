import sys, os, json, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corpus import PREGUNTAS, DOCS

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
# >>>
r = next(r for r in R if r["id"] == "q019")      # una de las 36 sin documento
print("P:", next(p for p in PREGUNTAS if p["id"] == "q019")["texto"][:54])
print("correcto:", DOCS[r["oro"]["docs"][0]]["titulo"])
print("contexto:", [DOCS[j]["titulo"][:16] for j in r["rerank"]["docs"]])
print(textwrap.fill("respuesta: " + r["rerank"]["respuesta"], 58))
# <<<
