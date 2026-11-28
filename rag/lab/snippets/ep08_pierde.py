import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corpus import DOCS, PREGUNTAS
from _rerank import rankings, ORO

antes, despues = rankings()
# >>>
for qid in ["q019", "q040"]:                    # dos que el reranker empeora
    k = next(i for i, p in enumerate(PREGUNTAS) if p["id"] == qid)
    ra = list(antes[k]).index(ORO[k]) + 1       # puesto del correcto
    rd = list(despues[k]).index(ORO[k]) + 1
    print(PREGUNTAS[k]["texto"][:58])
    print(f"  correcto: {DOCS[ORO[k]]['titulo'][:24]}  puesto {ra} -> {rd}")
    print(f"  1º después: {DOCS[despues[k][0]]['titulo'][:30]}")
# <<<
