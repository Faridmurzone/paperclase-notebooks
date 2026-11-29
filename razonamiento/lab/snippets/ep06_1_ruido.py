import torch
torch.manual_seed(0)
# Política de juguete: cuatro respuestas posibles a «¿7 + 8 × 2?»
respuestas = ["21", "23", "24", "sin formato"]
r = torch.tensor([1., 2., 1., 0.])        # formato (1) + correcta (1)
theta = torch.zeros(4)                    # logits: arranca uniforme
pi = theta.softmax(0)
# >>>
def estimar(b, n=10_000):
    a = torch.multinomial(pi, n, replacement=True)    # n muestras
    grad_logp = torch.eye(4)[a] - pi                  # ∇θ log π(a)
    return (r[a] - b)[:, None] * grad_logp            # una estimación por fila

exacto = (pi[:, None] * r[:, None] * (torch.eye(4) - pi)).sum(0)
fmt = lambda v: "".join(f"{x:7.3f}" for x in v.tolist())
print("exacto", fmt(exacto))
for b in [0.0, 1.0]:
    g = estimar(b)
    print(f"b = {b:.0f}", fmt(g.mean(0)))
    print(f"      varianza {g.var(0).sum():.3f}")
# <<<
