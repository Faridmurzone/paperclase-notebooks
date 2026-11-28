import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import rollo2d
from _ruido import Ruido
from _unet import MLP2D

# >>>
torch.manual_seed(0)
R = Ruido(1000)
X = rollo2d(20000)
red = MLP2D()
opt = torch.optim.Adam(red.parameters(), lr=1e-3)
for paso in range(1, 1501):
    x0 = X[torch.randint(0, len(X), (256,))]
    t = torch.randint(1, 1001, (256,))
    xt, eps = R.q_sample(x0, t)
    loss = ((red(xt, t) - eps) ** 2).mean()
    opt.zero_grad()
    loss.backward()                         # backprop
    opt.step()
    if paso in (1, 100, 500, 1500):
        print(f"paso {paso:4d}: pérdida {loss.item():.3f}")
# <<<
