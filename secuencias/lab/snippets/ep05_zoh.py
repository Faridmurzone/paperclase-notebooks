"""ep05: discretizar con zero-order hold: de (A, B, Δ) a (Ā, B̄). Escalar y con A diagonal."""
import torch

torch.set_printoptions(precision=4)
# >>>
delta = 0.1
a, b = torch.tensor(-1.0), torch.tensor(1.0)
a_bar = torch.exp(delta * a)                  # Ā = e^{Δa}
b_bar = (a_bar - 1) / a * b                   # B̄ = (e^{Δa} − 1)/a · b
print(f"ZOH:    Ā = {a_bar:.4f}   B̄ = {b_bar:.4f}")
print(f"Euler:  Ā = {1 + delta * a:.4f}   B̄ = {delta * b:.4f}")

A = torch.diag(torch.tensor([-1.0, -0.5, -0.1]))   # N = 3 estados
B = torch.ones(3, 1)
dA = delta * A
A_bar = torch.linalg.matrix_exp(dA)                # exponencial de matriz
B_bar = torch.linalg.solve(dA, A_bar - torch.eye(3)) @ (delta * B)
print("diag Ā:", A_bar.diagonal())
print("B̄:     ", B_bar.squeeze())
# <<<
