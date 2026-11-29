"""ep02: un paso de una RNN con números chicos (estado de 3, entrada de 2)."""
import torch

# >>>
W = torch.tensor([[0.5, -0.3, 0.0],      # estado → estado (3 × 3)
                  [0.2, 0.4, 0.1],
                  [0.0, 0.3, -0.6]])
U = torch.tensor([[1.0, 0.0],            # entrada → estado (3 × 2)
                  [0.0, 1.0],
                  [0.5, -0.5]])
b = torch.zeros(3)
r2 = lambda t: [round(v, 2) for v in t.tolist()]   # para imprimir

h = torch.zeros(3)                         # h₀: el estado arranca en cero
for x in [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]:
    pre = W @ h + U @ x + b                # mezcla lo viejo con lo nuevo
    h = torch.tanh(pre)                    # aplasta entre -1 y 1
    print(r2(pre), "→ h =", r2(h))
print("tamaño del estado:", h.shape)
# <<<
