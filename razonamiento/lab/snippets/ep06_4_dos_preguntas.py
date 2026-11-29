import torch
torch.manual_seed(0)
# >>>
# Dos preguntas, cuatro respuestas cada una, política uniforme
r = torch.tensor([[2., 2., 2., 1.],     # fácil: casi todas bien
                  [0., 0., 1., 0.]])    # difícil: casi todas mal
pi = torch.full((2, 4), 0.25)
n = 100_000
q = torch.randint(0, 2, (n,))                  # qué pregunta toca
a = torch.randint(0, 4, (n,))                  # qué responde
R = r[q, a]
grad = torch.zeros(n, 2, 4)                    # ∇ log π: solo la fila q
grad[torch.arange(n), q] = torch.eye(4)[a] - pi[q]
grad = grad.flatten(1)
V = (pi * r).sum(1)                       # R esperada de cada pregunta
for nombre, b in [("sin baseline", 0.0), ("b global", R.mean()),
                  ("b por pregunta", V[q])]:
    g = (R - b)[:, None] * grad
    print(f"{nombre:15} varianza {g.var(0).sum():.3f}")
print("V(fácil), V(difícil):", V.numpy())
# <<<
