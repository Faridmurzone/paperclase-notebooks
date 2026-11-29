"""ep04: el feature map φ(x) = elu(x) + 1 de Katharopoulos et al. 2020: siempre positivo, como la exponencial."""
import torch
import torch.nn.functional as F

# >>>
x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 2.0])
phi = F.elu(x) + 1           # elu: x si x > 0, eˣ − 1 si no
print("x        ", x.tolist())
print("elu(x)+1 ", [round(v, 3) for v in phi.tolist()])
print("exp(x)   ", [round(v, 3) for v in x.exp().tolist()])

torch.manual_seed(0)
q, k = torch.randn(4), torch.randn(4)
sim = (F.elu(q) + 1) @ (F.elu(k) + 1)
print("similitud φ(q)·φ(k) =", round(sim.item(), 3), "> 0")
# <<<
