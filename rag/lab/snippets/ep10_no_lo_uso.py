import sys, os, json, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corpus import PREGUNTAS, DOCS

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
# >>>
r = next(r for r in R if r["id"] == "q033")
oro, docs = r["oro"]["docs"][0], r["rerank"]["docs"]
print("P:", next(p for p in PREGUNTAS if p["id"] == "q033")["texto"])
print("posición del correcto en el contexto:", docs.index(oro) + 1, "de 3")
print(textwrap.fill("doc: " + DOCS[oro]["texto"][:150] + "…", 58))
print("respuesta con rerank:", r["rerank"]["respuesta"])
print("respuesta con oro:   ", r["oro"]["respuesta"])
# <<<
