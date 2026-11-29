import json, os
import torch
import torch.nn as nn
torch.manual_seed(0)
AQUI = os.path.dirname(os.path.abspath(__file__))
INICIO = 10                          # token extra: «todavía no escribí nada»
curva = []
# >>>
class Politica(nn.Module):           # «a + b =» → dos tokens: decena, unidad
    def __init__(self, d=32):
        super().__init__()
        self.emb = nn.Embedding(11, d)   # dígitos 0–9 y el token INICIO
        self.red = nn.Sequential(nn.Linear(3 * d, 128), nn.ReLU(),
                                 nn.Linear(128, 10))
    def dist(self, a, b, prev):          # π(· | a, b, token anterior)
        x = torch.cat([self.emb(a), self.emb(b), self.emb(prev)], -1)
        return torch.distributions.Categorical(logits=self.red(x))

pi = Politica(); opt = torch.optim.Adam(pi.parameters(), lr=1e-3)
for paso in range(1201):
    a, b = torch.randint(0, 10, (2, 256))           # 256 problemas
    d1 = pi.dist(a, b, torch.full_like(a, INICIO)); y1 = d1.sample()
    d2 = pi.dist(a, b, y1); y2 = d2.sample()        # el 2º ve al 1º
    r = ((10 * y1 + y2) == a + b).float()           # verificador: 0 o 1
    logp = d1.log_prob(y1) + d2.log_prob(y2)        # Σ_t log π(y_t | ·)
    loss = -(r * logp).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if paso % 300 == 0:
        print(f"paso {paso:4d}   reward promedio {r.mean():.2f}")
# <<<
    curva.append(r.mean().item())
with torch.no_grad():                # los 100 problemas posibles, uno por uno
    a, b = [t.flatten() for t in torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")]
    s = a + b
    pc = pi.dist(a, b, torch.full_like(a, INICIO)).probs[range(100), s // 10] * pi.dist(a, b, s // 10).probs[range(100), s % 10]
print(f"p(correcta) > 0,9: {(pc > 0.9).sum()} problemas")
print(f"p(correcta) < 0,01: {(pc < 0.01).sum()} problemas")
json.dump(dict(curva=curva, p_alta=int((pc > 0.9).sum()), p_baja=int((pc < 0.01).sum())),
          open(os.path.join(AQUI, "..", "datos", "ep05_secuencia.json"), "w"))
