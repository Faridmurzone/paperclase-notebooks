"""ep01: greedy sobre los 200 problemas del set de evaluación, con cuatro pedidos distintos → datos/ep01_greedy.json"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets")]
from _preparar_comun import correr, guardar, problemas, prompt_chat
from _aritmetica import instruccion, SISTEMA
P = problemas()
out = {m: correr(m, P, lambda tok, p, m=m: prompt_chat(tok, instruccion(p, m)), 1, 0.0, 1.0) for m in ("directo", "cot", "formato")}
out["sistema"] = correr("sistema", P, lambda tok, p: prompt_chat(tok, p["pregunta"], sistema=SISTEMA), 1, 0.0, 1.0)
guardar("ep01_greedy.json", out)
