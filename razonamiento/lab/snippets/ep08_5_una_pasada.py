import torch
torch.manual_seed(0)
G, T = 4, 6
logits = torch.randn(G, T, 10, requires_grad=True)     # una política chiquita
tokens = torch.randint(0, 10, (G, T))
A = torch.tensor([1.5, -0.5, -0.5, -0.5])
def logp_de(lg):
    return lg.log_softmax(-1).gather(2, tokens[..., None])[..., 0]
# >>>
logp = logp_de(logits)
logp_old = logp.detach()               # recién muestreado: π_old = π_θ

ratio = (logp - logp_old).exp()        # vale 1 en todos los tokens
grpo = -torch.min(ratio * A[:, None],
                  ratio.clamp(0.8, 1.2) * A[:, None]).mean()
g_grpo, = torch.autograd.grad(grpo, logits, retain_graph=True)

reinforce = -(A[:, None] * logp).mean()  # REINFORCE con ventaja
g_rf, = torch.autograd.grad(reinforce, logits)

print("ratio:", ratio.detach().unique().numpy())
print("¿mismo gradiente?", torch.allclose(g_grpo, g_rf))
# <<<
