"""Precomputa el experimento de posición de ep10 → lab/datos/ep10_posicion.json.
Para cada pregunta: el documento correcto + 4 distractores (los 4 primeros documentos NO correctos del bi-encoder),
con el correcto en la posición 1, 3 o 5 de 5. Greedy, CPU. Uso: .venv/bin/python -I preparar_ep10.py"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
from _corpus import DOCS, PREGUNTAS, firma, texto_doc
from _rerank import rankings, ORO
from _generador import armar_prompt, generar, GEN

antes, _ = rankings()
out = {"firma": firma(), "modelo": GEN, "preguntas": []}
t0 = time.time()
for k, p in enumerate(PREGUNTAS):
    distractores = [int(j) for j in antes[k] if j != ORO[k]][:4]
    fila = {"id": p["id"], "tipo": p["tipo"], "oro": ORO[k], "distractores": distractores}
    for pos in [1, 3, 5]:
        docs = distractores[:pos - 1] + [ORO[k]] + distractores[pos - 1:]
        fila[f"pos{pos}"] = generar(armar_prompt(p["texto"], [texto_doc(DOCS[j]) for j in docs]))
    out["preguntas"].append(fila)
    print(k, round(time.time() - t0), flush=True)
dst = os.path.join(AQUI, "datos", "ep10_posicion.json")
json.dump(out, open(dst + ".tmp", "w"), indent=1, ensure_ascii=False)
os.replace(dst + ".tmp", dst)
print("listo", dst)
