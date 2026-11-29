"""ep04: sin softmax, (QKᵀ)V = Q(KᵀV): el mismo resultado con otro orden y otro costo."""
import torch

torch.manual_seed(0)
# >>>
n, d = 6, 3
Q, K, V = torch.rand(n, d), torch.rand(n, d), torch.rand(n, d)
izq = (Q @ K.T) @ V          # (n × n) primero, como la atención
der = Q @ (K.T @ V)          # (d × d) primero
print("Q Kᵀ:", tuple((Q @ K.T).shape), "  Kᵀ V:", tuple((K.T @ V).shape))
print("diferencia máxima:", f"{(izq - der).abs().max().item():.1e}")

def costo(n, d):             # multiplicaciones de cada orden
    return 2 * n * n * d, 2 * n * d * d
for n in [1_024, 4_096, 16_384]:
    a, b = costo(n, 64)
    print(f"n={n:6d}:  (QKᵀ)V {a:.1e}  Q(KᵀV) {b:.1e}  ×{a / b:.0f}")
# <<<
