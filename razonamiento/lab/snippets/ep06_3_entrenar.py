import json, os, torch
r = torch.tensor([1., 2., 1., 0.])        # «21», «23» (correcta), «24», sin formato
# >>>
def entrenar(con_baseline, semillas=500, pasos=40, n=4, lr=0.5):
    torch.manual_seed(0)
    theta = torch.zeros(semillas, 4, requires_grad=True)  # 500 corridas
    curva = []
    for paso in range(pasos):
        pi = theta.softmax(-1)
        a = torch.multinomial(pi.detach(), n, replacement=True)
        R = r[a]                                          # recompensas
        b = (R.sum(1, keepdim=True) - R) / (n - 1) if con_baseline else 0.0
        loss = -((R - b) * pi.gather(1, a).log()).sum()   # REINFORCE
        g, = torch.autograd.grad(loss, theta)
        theta.data -= lr * g / n
        curva.append(pi[:, 1].detach())                   # P(«23»)
    return torch.stack(curva)                             # pasos × 500
for nombre, cb in [("sin baseline", False), ("con baseline", True)]:
    c = entrenar(cb)
    print(f"{nombre}: paso 10 {c[10].mean():.2f} ± {c[10].std():.2f}"
          f" · paso 40 {c[-1].mean():.2f} ± {c[-1].std():.2f}")
# <<<
    curvas = locals().setdefault("curvas", {})
    curvas[nombre] = {"media": c.mean(1).tolist(), "p10": c.quantile(0.1, 1).tolist(), "p90": c.quantile(0.9, 1).tolist()}
json.dump(curvas, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "ep06_curvas.json"), "w"))
