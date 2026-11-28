"""ep01 — skip-gram con negative sampling (word2vec de juguete) sobre el corpus sintético, en CPU."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collections import Counter

import torch
import torch.nn.functional as F
from _corpus import DOCS, texto_doc
from _encoder import tokenizar

torch.manual_seed(0)
frases = [tokenizar(texto_doc(d)) for d in DOCS]
cnt = Counter(w for f in frases for w in f)
vocab = sorted(w for w, c in cnt.items() if c >= 3)
ix = {w: i for i, w in enumerate(vocab)}
pares = torch.tensor([(ix[f[i]], ix[f[j]]) for f in frases for i in range(len(f))
                      for j in range(max(0, i - 2), min(len(f), i + 3))
                      if i != j and f[i] in ix and f[j] in ix])
frec = torch.tensor([cnt[w] for w in vocab], dtype=torch.float) ** 0.75
V, d = len(vocab), 32


def vecinos(w, n=3):
    Wn = F.normalize(W.detach(), dim=-1)
    s = Wn @ Wn[ix[w]]
    return [vocab[j] for j in s.topk(n + 1).indices[1:]]


print(f"{V} palabras, {len(pares)} pares (centro, contexto)")
# >>>
W = (torch.randn(V, d) * 0.1).requires_grad_()   # la palabra como centro
C = (torch.randn(V, d) * 0.1).requires_grad_()   # la palabra como contexto
opt = torch.optim.Adam([W, C], lr=0.01)
for epoch in range(30):
    for b in pares[torch.randperm(len(pares))].split(512):
        c, o = b[:, 0], b[:, 1]                    # centro y contexto real
        neg = torch.multinomial(frec, len(b) * 5, True).view(-1, 5)
        pos = (W[c] * C[o]).sum(-1)                # w · c  del par real
        ng = (W[c, None] * C[neg]).sum(-1)         # w · c  de 5 al azar
        loss = -(F.logsigmoid(pos) + F.logsigmoid(-ng).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
print(f"pérdida final: {loss.item():.2f}")
for w in ["naranja", "acero", "montaña"]:
    print(w, "→", ", ".join(vecinos(w)))
# <<<
