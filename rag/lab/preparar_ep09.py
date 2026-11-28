"""Precomputa las respuestas de Qwen2.5-0.5B-Instruct para ep09 (y ep10) → lab/datos/ep09_respuestas.json.
Para cada una de las 101 preguntas, cuatro condiciones (greedy, CPU):
  sin    : la pregunta sola
  bi     : los 3 primeros documentos del bi-encoder
  rerank : los 3 primeros después del cross-encoder (el pipeline de ep08)
  oro    : solo el documento correcto
Uso: .venv/bin/python -I preparar_ep09.py"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
from _corpus import DOCS, PREGUNTAS, firma, texto_doc
from _rerank import rankings, ORO
from _generador import armar_prompt, generar, GEN

antes, despues = rankings()
out = {"firma": firma(), "modelo": GEN, "preguntas": []}
t0 = time.time()
for k, p in enumerate(PREGUNTAS):
    conds = {"sin": None, "bi": [int(j) for j in antes[k][:3]], "rerank": [int(j) for j in despues[k][:3]], "oro": [ORO[k]]}
    fila = {"id": p["id"], "tipo": p["tipo"], "oro": ORO[k]}
    for c, docs in conds.items():
        fila[c] = {"docs": docs, "respuesta": generar(armar_prompt(p["texto"], None if docs is None else [texto_doc(DOCS[j]) for j in docs]))}
    out["preguntas"].append(fila)
    print(k, round(time.time() - t0), flush=True)
dst = os.path.join(AQUI, "datos", "ep09_respuestas.json")
json.dump(out, open(dst + ".tmp", "w"), indent=1, ensure_ascii=False)
os.replace(dst + ".tmp", dst)
print("listo", dst)
