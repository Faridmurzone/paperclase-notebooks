import torch
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
# >>>
T, d_in, d_out = 1024, 128, 512          # 1024 tokens, una capa de 128 -> 512
X = torch.randn(T, d_in, requires_grad=True)
W = torch.randn(d_in, d_out, requires_grad=True)
with FlopCounterMode(display=False) as fwd:
    Y = X @ W                            # forward
G = torch.randn(T, d_out)                # gradiente que llega desde arriba: dL/dY
with FlopCounterMode(display=False) as bwd:
    Y.backward(G)                        # backward
gX, gW = G @ W.T, X.T @ G                # las dos cuentas a mano
print("gX igual:", torch.allclose(X.grad, gX, atol=1e-3),
      " gW igual:", torch.allclose(W.grad, gW, atol=1e-3))
P = d_in * d_out                         # parámetros de la capa
print(f"forward:  {fwd.get_total_flops() / (T * P):.0f} FLOPs por parámetro y token")
print(f"backward: {bwd.get_total_flops() / (T * P):.0f} FLOPs por parámetro y token")
# <<<
