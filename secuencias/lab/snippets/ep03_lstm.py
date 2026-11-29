"""ep03: una celda LSTM escrita a mano, comparada con nn.LSTM de PyTorch con los mismos pesos."""
import torch

torch.manual_seed(0)
d_in, d = 3, 4
ref = torch.nn.LSTM(d_in, d)                      # la de PyTorch, para comparar
W_ih, W_hh = ref.weight_ih_l0, ref.weight_hh_l0   # (4d × d_in), (4d × d)
b = ref.bias_ih_l0 + ref.bias_hh_l0
# >>>
def lstm_paso(x, h, c):
    z = W_ih @ x + W_hh @ h + b                  # las 4 gates de una vez
    i, f, g, o = z.chunk(4)                      # orden de PyTorch
    i, f, o = i.sigmoid(), f.sigmoid(), o.sigmoid()
    g = g.tanh()                                 # candidato
    c = f * c + i * g                            # la cinta: se suma
    h = o * c.tanh()                             # lo que se muestra
    return h, c

xs = torch.randn(5, d_in)
h, c = torch.zeros(d), torch.zeros(d)
for x in xs:
    h, c = lstm_paso(x, h, c)
h_ref = ref(xs)[0][-1]
print("h a mano  ", [round(v, 4) for v in h.tolist()])
print("nn.LSTM   ", [round(v, 4) for v in h_ref.tolist()])
# <<<
