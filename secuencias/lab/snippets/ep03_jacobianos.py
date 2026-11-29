"""ep03: cuánto gradiente llega a hₜ desde el último estado, en una RNN al azar, según el radio espectral de W."""
import torch

torch.manual_seed(0)
d, T = 32, 60
Q, _ = torch.linalg.qr(torch.randn(d, d))       # matriz ortogonal: todos los autovalores con |λ| = 1
xs = 0.5 * torch.randn(T, d)
u = torch.randn(d) / d ** 0.5
# >>>
print("pasos hacia atrás:   1        10       20       40")
for rho in [0.5, 1.0, 1.5]:
    W = rho * Q                       # radio espectral = rho
    h = torch.zeros(d, requires_grad=True)
    hs = []
    for x in xs:
        h = torch.tanh(W @ h + x)
        h.retain_grad()               # guardar dL/dh de cada paso
        hs.append(h)
    L = (u * h).sum()                 # una pérdida que mira el final
    L.backward()
    normas = [hs[-1 - k].grad.norm().item() for k in [1, 10, 20, 40]]
    print(f"rho {rho}  ‖dL/dh‖", "  ".join(f"{v:7.1e}" for v in normas))
# <<<
