"""ep04 — la pérdida InfoNCE con in-batch negatives, sobre un batch de juguete de 4 pares."""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
# 4 consultas y sus 4 documentos (vectores de 8 números): cada documento = su consulta + ruido
q = F.normalize(torch.randn(4, 8), dim=-1)
d = F.normalize(q + 0.5 * torch.randn(4, 8), dim=-1)
# >>>
tau = 0.05
S = q @ d.T / tau                   # (4, 4)
etiquetas = torch.arange(4)         # positivo: columna i
loss = F.cross_entropy(S, etiquetas)

p = S.softmax(dim=1)
a_mano = -torch.log(p.diagonal()).mean()
print("cosenos:\n", (q @ d.T).numpy().round(2))
print("p(positivo):", p.diagonal().numpy().round(3))
print(f"loss = {loss:.3f}   a mano = {a_mano:.3f}")
# <<<
