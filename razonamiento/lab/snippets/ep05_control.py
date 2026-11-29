# Control de ep05_secuencia (no tiene escena propia): ¿le falta capacidad a la red, o se clavó?
import torch
import torch.nn as nn
INICIO = 10
class Politica(nn.Module):           # la misma red de ep05_secuencia.py
    def __init__(self, d=32):
        super().__init__()
        self.emb = nn.Embedding(11, d)
        self.red = nn.Sequential(nn.Linear(3 * d, 128), nn.ReLU(), nn.Linear(128, 10))
    def dist(self, a, b, prev):
        x = torch.cat([self.emb(a), self.emb(b), self.emb(prev)], -1)
        return torch.distributions.Categorical(logits=self.red(x))
a_all, b_all = [t.flatten() for t in torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")]
s_all = a_all + b_all
# >>>
torch.manual_seed(0)                 # 1) la corrida RL de ep05_secuencia, idéntica
pi = Politica(); opt = torch.optim.Adam(pi.parameters(), lr=1e-3)
for paso in range(1201):
    a, b = torch.randint(0, 10, (2, 256))
    d1 = pi.dist(a, b, torch.full_like(a, INICIO)); y1 = d1.sample()
    d2 = pi.dist(a, b, y1); y2 = d2.sample()
    r = ((10 * y1 + y2) == a + b).float()
    loss = -(r * (d1.log_prob(y1) + d2.log_prob(y2))).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    p1 = pi.dist(a_all, b_all, torch.full_like(a_all, INICIO)).probs
    y1 = p1.argmax(-1); p2 = pi.dist(a_all, b_all, y1).probs; y2 = p2.argmax(-1)
    p_greedy = p1.max(-1).values * p2.max(-1).values
    mal = (10 * y1 + y2) != s_all
print(f"RL: greedy erra en {int(mal.sum())} de 100; en esos, p(su respuesta) media {p_greedy[mal].mean():.2f}")

torch.manual_seed(0)                 # 2) la misma red, con las respuestas correctas (supervisado)
sup = Politica(); opt = torch.optim.Adam(sup.parameters(), lr=1e-3)
for paso in range(1201):
    a, b = torch.randint(0, 10, (2, 256)); s = a + b
    loss = -(sup.dist(a, b, torch.full_like(a, INICIO)).log_prob(s // 10) + sup.dist(a, b, s // 10).log_prob(s % 10)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    y1 = sup.dist(a_all, b_all, torch.full_like(a_all, INICIO)).probs.argmax(-1)
    y2 = sup.dist(a_all, b_all, y1).probs.argmax(-1)
print(f"supervisado: greedy acierta {int(((10 * y1 + y2) == s_all).sum())} de 100")
# <<<
