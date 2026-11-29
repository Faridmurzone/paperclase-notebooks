"""ep02: BPTT a mano con una RNN escalar de tres pasos, comparada con autograd."""
import torch

# >>>
w = torch.tensor(0.8, requires_grad=True)     # estado → estado
u = torch.tensor(0.5, requires_grad=True)     # entrada → estado
xs = [1.0, -1.0, 2.0]
h = torch.tensor(0.0)
hs = []
for x in xs:
    h = torch.tanh(w * h + u * x)
    hs.append(h)
perdida = (h - 1.0) ** 2                      # solo miramos el último estado
perdida.backward()
print("h:", [round(v.item(), 3) for v in hs])
print("pérdida:", round(perdida.item(), 3))
# a mano: dL/dh₃, y cada paso multiplica por (1 − hₜ²)·w
g = 2 * (hs[2] - 1.0)
dw = 0.0
for t in [2, 1, 0]:
    h_prev = hs[t - 1] if t > 0 else torch.tensor(0.0)
    g_pre = g * (1 - hs[t] ** 2)              # derivada de tanh
    dw += g_pre * h_prev                      # aporte del paso t a dL/dw
    aporte = (g_pre * h_prev).item() + 0.0
    print(f"paso {t + 1}: dL/dh {g.item():+.3f}  aporte {aporte:+.3f}")
    g = g_pre * w                             # viaja al estado anterior
print(f"a mano {dw.item():+.4f}  autograd {w.grad.item():+.4f}")
# <<<
