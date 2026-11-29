"""ep05: el mismo SSM discreto calculado de dos formas: recurrencia (loop) y convolution con el kernel K."""
import torch

torch.manual_seed(0)
N, L, delta = 4, 64, 0.1
A = -torch.tensor([0.5, 1.0, 2.0, 4.0])      # A diagonal: N valores negativos
B, C = torch.randn(N), torch.randn(N)
x = torch.randn(L)
# >>>
A_bar = torch.exp(delta * A)                 # ZOH, coordenada por coordenada
B_bar = (A_bar - 1) / A * B

h, y_rec = torch.zeros(N), []
for xk in x:                                 # modo recurrencia
    h = A_bar * h + B_bar * xk
    y_rec.append((C * h).sum())
y_rec = torch.stack(y_rec)

j = torch.arange(L)
K = (C * B_bar * A_bar ** j[:, None]).sum(-1)    # Kⱼ = C Āʲ B̄
y_conv = torch.stack([(K[:k + 1].flip(0) * x[:k + 1]).sum()
                      for k in range(L)])        # yₖ = Σⱼ Kⱼ xₖ₋ⱼ
print("K₀..K₃:", [round(v, 4) for v in K[:4].tolist()])
print("diferencia máxima:", f"{(y_rec - y_conv).abs().max().item():.1e}")
# <<<
