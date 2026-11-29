import torch
# >>>
# log-probs de los mismos 4 tokens bajo π_old (cuando se muestreó)
logp_old = torch.log(torch.tensor([0.50, 0.20, 0.90, 0.05]))
# y bajo π_θ después de algunos pasos de gradiente
logp_new = torch.log(torch.tensor([0.60, 0.10, 0.90, 0.09]))

ratio = (logp_new - logp_old).exp()        # π_θ / π_old, sin dividir
print("π_old:", logp_old.exp().numpy().round(2))
print("π_θ:  ", logp_new.exp().numpy().round(2))
print("ratio:", ratio.numpy().round(2))
# <<<
