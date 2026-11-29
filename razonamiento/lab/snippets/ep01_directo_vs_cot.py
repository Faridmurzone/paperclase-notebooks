import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat, generar
tok, model = cargar()
# >>>
q = "¿Cuánto es 37 * 4 + 18?"
directo = q + " Respondé solo con el número."
cot = q + " Pensá paso a paso y al final escribí la respuesta."

r1, r2 = generar([prompt_chat(tok, directo), prompt_chat(tok, cot)],
                 temperatura=0.0)          # greedy: siempre el más probable
print("directo:", r1[0])
print("con chain of thought:")
for linea in r2[0].splitlines():
    if "=" in linea:
        print("  ", linea.strip()[:52])
print("tokens generados:", len(tok(r1[0]).input_ids), "vs", len(tok(r2[0]).input_ids))
# <<<
