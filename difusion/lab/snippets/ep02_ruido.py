import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig

# >>>
torch.manual_seed(0)
eps = torch.randn(100_000)            # ruido N(0, 1)
print(f"media {eps.mean():.3f} · desvío {eps.std():.3f}")
for k in (1, 2, 3):
    dentro = (eps.abs() < k).float().mean()
    print(f"|ε| < {k}: {dentro:.1%}")
mu, sigma = 2.0, 0.5
x = mu + sigma * eps                  # N(2, 0.5²) a partir de N(0, 1)
print(f"x: media {x.mean():.2f} · desvío {x.std():.2f}")
# <<<
h, b = torch.histogram(eps, bins=40, range=(-4.0, 4.0), density=True)
c = (b[:-1] + b[1:]) / 2
xs = torch.linspace(-4, 4, 81)
guardar_fig("ep02_ruido.json", {"hist": [[round(float(a), 2), round(float(v), 4)] for a, v in zip(c, h)],
                                "teo": [[round(float(a), 2), round(float(torch.exp(-a * a / 2) / math.sqrt(2 * math.pi)), 4)] for a in xs]})
