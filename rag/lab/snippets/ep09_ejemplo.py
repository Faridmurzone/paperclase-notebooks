import sys, os, json, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corpus import PREGUNTAS, DOCS

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
# >>>
r = next(r for r in R if r["id"] == "q030")
print("P:", next(p for p in PREGUNTAS if p["id"] == "q030")["texto"])
for cond in ["bi", "rerank"]:
    trae = r["oro"]["docs"][0] in r[cond]["docs"]   # ¿el correcto está?
    print(f"[{cond}] correcto en el contexto: {trae}")
    print(textwrap.indent(textwrap.fill(r[cond]["respuesta"], 54), "   "))
# <<<
