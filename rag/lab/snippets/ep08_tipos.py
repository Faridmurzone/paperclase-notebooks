import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _corpus import PREGUNTAS
from _encoder import recall_at_k
from _rerank import rankings, ORO

antes, despues = rankings()       # los rankings de ep08_rerank, desde la caché
# >>>
print("tipo         n   R@1 antes   R@1 después")
for tipo in ["codigo", "parafrasis", "largo"]:
    i = [k for k, p in enumerate(PREGUNTAS) if p["tipo"] == tipo]
    oro = [ORO[k] for k in i]
    print(f"{tipo:10} {len(i):3}      {recall_at_k(antes[i], oro, 1):.2f}"
          f"        {recall_at_k(despues[i], oro, 1):.2f}")
# <<<
