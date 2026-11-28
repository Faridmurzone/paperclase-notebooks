import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textwrap
from _corpus import DOCS, PREGUNTAS, texto_doc
from _rerank import rankings
from _generador import cargar_gen, armar_prompt

tok, modelo = cargar_gen()
_, despues = rankings()
k = next(i for i, p in enumerate(PREGUNTAS) if p["id"] == "q015")
pregunta = PREGUNTAS[k]["texto"]
docs = [texto_doc(DOCS[j]) for j in despues[k][:3]]
# >>>
def responder(mensajes):
    ids = tok.apply_chat_template(mensajes, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    out = modelo.generate(**ids, max_new_tokens=48, do_sample=False)  # greedy
    return tok.decode(out[0, ids["input_ids"].shape[1]:],
                      skip_special_tokens=True)

print("P:", pregunta)
for nombre, m in [("sin contexto", armar_prompt(pregunta)),
                  ("con contexto", armar_prompt(pregunta, docs))]:
    print(textwrap.fill(f"{nombre}: {responder(m)}", 58))
# <<<
