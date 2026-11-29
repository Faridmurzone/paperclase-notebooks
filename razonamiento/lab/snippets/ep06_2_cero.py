import torch
torch.manual_seed(3)
# >>>
theta = torch.randn(4, requires_grad=True)   # cualquier política
pi = theta.softmax(0)
logp = pi.log()
# Σ_a π(a) ∇ log π(a), calculado término por término
total = torch.zeros(4)
for a in range(4):
    g, = torch.autograd.grad(logp[a], theta, retain_graph=True)
    total += pi[a].detach() * g
print("π:                ", pi.detach().numpy().round(3))
print("Σ π(a) ∇log π(a): ", total.numpy().round(6) + 0.0)
# <<<
