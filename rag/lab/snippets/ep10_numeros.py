import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corpus import DOCS, PREGUNTAS, texto_doc

AQUI = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(AQUI, "..", "datos", "ep09_respuestas.json")))["preguntas"]
P = {p["id"]: p for p in PREGUNTAS}
# >>>
NUM = re.compile(r"\d+(?:\.\d+)?")

def numeros_inventados(respuesta, docs, pregunta):
    permitidos = NUM.findall(" ".join(texto_doc(DOCS[j]) for j in docs) + " " + pregunta)
    return [x for x in NUM.findall(respuesta) if x not in permitidos]

for cond in ["rerank", "oro"]:
    malos = [(r["id"], numeros_inventados(r[cond]["respuesta"], r[cond]["docs"],
                                          P[r["id"]]["texto"])) for r in R]
    malos = [m for m in malos if m[1]]
    print(f"{cond:6}: {len(malos)} con números fuera del contexto  {malos}")
# <<<
