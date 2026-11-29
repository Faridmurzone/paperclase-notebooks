import json, os
import torch
torch.manual_seed(0)
correcta = 0
curva = []
# >>>
theta = torch.tensor([0.0, 1.0, 0.5, -0.5], requires_grad=True)
opt = torch.optim.SGD([theta], lr=0.5)

for paso in range(41):
    pi = torch.softmax(theta, dim=0)
    a = torch.multinomial(pi.detach(), 16, replacement=True)
    r = (a == correcta).float()                 # verificador
    logp = torch.log(pi[a])                     # log π(a_i)
    loss = -(r * logp).mean()                   # subir lo que salió bien
    curva.append(pi[correcta].item())
    opt.zero_grad(); loss.backward(); opt.step()
    if paso % 8 == 0:
        print(f"paso {paso:2d}  π(12) = {pi[correcta]:.2f}"
              f"  aciertos {int(r.sum()):2d}/16")
# <<<
json.dump(dict(curva=curva), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "ep05_bandido.json"), "w"))
