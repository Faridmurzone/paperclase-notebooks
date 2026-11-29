"""ep02: la RNN recorre una secuencia con un loop; los pesos son los mismos en cada paso."""
import torch
import torch.nn as nn

torch.manual_seed(0)
# >>>
class RNN(nn.Module):
    def __init__(self, d_in, d):
        super().__init__()
        self.U = nn.Linear(d_in, d)               # entrada → estado
        self.W = nn.Linear(d, d, bias=False)      # estado → estado

    def forward(self, xs):                        # xs: (T, d_in)
        h = torch.zeros(self.W.in_features)
        estados = []
        for x in xs:                              # un paso por token
            h = torch.tanh(self.W(h) + self.U(x))
            estados.append(h)
        return torch.stack(estados)               # (T, d)

rnn = RNN(d_in=8, d=16)
params = sum(p.numel() for p in rnn.parameters())
for T in [10, 100, 1000]:
    H = rnn(torch.randn(T, 8))
    print(f"T={T:4d}: estados {tuple(H.shape)}")
print(f"último h: {H[-1].numel()} números; params: {params}")
# <<<
