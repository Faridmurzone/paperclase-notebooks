import torch
correcta = 0
theta = torch.tensor([0.0, 1.0, 0.5, -0.5], requires_grad=True)
# >>>
ver = lambda v: " ".join(f"{x:+.3f}" for x in v.tolist())
pi = torch.softmax(theta, dim=0)
torch.log(pi[1]).backward()                 # ∇ log π(13), con autograd
e = torch.tensor([0., 1., 0., 0.])          # one-hot de la acción 13
print("autograd ", ver(theta.grad))
print("e_a − π  ", ver(e - pi))

p = pi.detach()
exacto = p[correcta] * (torch.eye(4)[correcta] - p)   # ∇J sumando todo
print("∇J exacto", ver(exacto))
for semilla in range(3):                    # estimaciones con 16 muestras
    torch.manual_seed(semilla)
    a = torch.multinomial(p, 16, replacement=True)
    r = (a == correcta).float()
    g = (r[:, None] * (torch.eye(4)[a] - p)).mean(0)
    print("muestreo ", ver(g))
# <<<
