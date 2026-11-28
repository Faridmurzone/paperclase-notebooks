import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import DOCS, PREGUNTAS, texto_doc
from _encoder import cargar
from _rerank import rankings, cargar_cross, K

antes, _ = rankings()
tok_bi, _ = cargar()
tok_x, _ = cargar_cross()
# >>>
bi, cross = [], []
for p, r in zip(PREGUNTAS, antes):
    bi.append(len(tok_bi(p["texto"])["input_ids"]))      # 1 pasada, la pregunta
    pares = tok_x([p["texto"]] * K, [texto_doc(DOCS[j]) for j in r[:K]])
    cross.append(sum(len(ids) for ids in pares["input_ids"]))  # K pasadas
print(f"bi-encoder:    1 pasada,  {np.mean(bi):6.0f} tokens por pregunta")
print(f"cross-encoder: {K} pasadas, {np.mean(cross):6.0f} tokens por pregunta")
print(f"cross / bi: {np.mean(cross) / np.mean(bi):.0f} veces más tokens")
# <<<
