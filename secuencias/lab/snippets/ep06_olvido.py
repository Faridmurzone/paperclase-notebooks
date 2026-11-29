import math
import torch
torch.manual_seed(0)
# >>>
a, dt = -1.0, 0.1                  # un solo número de estado
a_barra = math.exp(dt * a)         # ZOH: ā = exp(Δ·a)
print(f"ā = {a_barra:.3f}")
for k in [10, 100, 1000]:          # cuánto queda de x hace k pasos
    print(f"  k = {k:4d}: queda {a_barra ** k:.1e}")

A = torch.randn(16, 16) / 4 - torch.eye(16)    # una A cualquiera
A_barra = torch.linalg.matrix_exp(dt * A)
autoval = torch.linalg.eigvals(A_barra).abs()
print(f"|autovalores de Ā|: {autoval.min():.3f} a {autoval.max():.3f}")
x = torch.randn(16)
for k in [100, 1000]:
    Ak_x = torch.linalg.matrix_power(A_barra, k) @ x
    print(f"  ‖Āᵏ x‖ / ‖x‖, k = {k}: {Ak_x.norm() / x.norm():.1e}")
# <<<
