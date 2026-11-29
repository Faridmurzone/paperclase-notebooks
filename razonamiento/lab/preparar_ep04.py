"""ep04 y ep05: 8 muestras por problema con el system prompt de formato (SISTEMA), T=1, top-p 0.9, sobre los primeros
100 problemas del set → datos/ep04_muestras.json"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets")]
from _preparar_comun import correr, guardar, problemas, prompt_chat
from _aritmetica import SISTEMA
P = problemas(100)
guardar("ep04_muestras.json", dict(sistema=correr("sistema", P, lambda tok, p: prompt_chat(tok, p["pregunta"], sistema=SISTEMA), 8, 1.0, 0.9, semilla=2)))
