import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat, generar, logprobs_respuesta
tok, model = cargar()
q = "¿Cuánto es 37 * 4 + 18?"
directo = prompt_chat(tok, q + " Respondé solo con el número.")
cot = prompt_chat(tok, q + " Pensá paso a paso y al final escribí la respuesta.")
razonamiento = generar([cot])[0][0]
pasos = razonamiento[:razonamiento.index("148 + 18 = ") + len("148 + 18 = ")]
# >>>
def p_respuesta(contexto, respuesta="166"):
    logp, toks = logprobs_respuesta(contexto, respuesta)   # un valor por token
    return logp, logp.sum()                  # log p(166) = suma de los 3

contextos = [("directo", directo),
             ("después de los pasos", cot + pasos)]
for nombre, ctx in contextos:
    logp, total = p_respuesta(ctx)
    por_digito = " ".join(f"{x:.2f}" for x in logp.tolist())
    print(f"{nombre}:")
    print(f"  log p por dígito: {por_digito}")
    print(f"  log p(166) = {total:.2f}  →  p = {total.exp():.4f}")
# <<<
