import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corpus import DOCS, PREGUNTAS, texto_doc
from _rerank import rankings
from _generador import cargar_gen

tok, _ = cargar_gen()
_, despues = rankings()
k = next(i for i, p in enumerate(PREGUNTAS) if p["id"] == "q015")
pregunta = PREGUNTAS[k]["texto"]
# >>>
docs = [texto_doc(DOCS[j]) for j in despues[k][:3]]   # top 3 del reranker
contexto = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
mensajes = [
    {"role": "system", "content": "Respondé la pregunta en una oración corta "
     "usando solo el contexto. Si el contexto no tiene la respuesta, "
     "decí: No sé."},
    {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"}]
texto = tok.apply_chat_template(mensajes, tokenize=False,
                                add_generation_prompt=True)
print(f"{len(tok(texto)['input_ids'])} tokens de prompt")
for linea in texto.splitlines()[:5] + ["…"] + texto.splitlines()[-3:]:
    print(linea[:58])
# <<<
