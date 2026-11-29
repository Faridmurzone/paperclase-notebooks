import torch
torch.manual_seed(0)
G, T = 4, 6                                         # 4 respuestas, hasta 6 tokens
logp_old = -torch.rand(G, T) * 2                    # log π_old de cada token
logp = (logp_old + 0.3 * torch.randn(G, T)).requires_grad_(True)
logp_ref = logp_old + 0.1 * torch.randn(G, T)
mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2,    # 0 = padding
                     [1] * 5 + [0], [1] * 3 + [0] * 3]).float()
A = torch.tensor([1.5, -0.5, -0.5, -0.5])           # ventajas del grupo
# >>>
def perdida_grpo(logp, logp_old, logp_ref, A, mask, eps=0.2, beta=0.04):
    ratio = (logp - logp_old).exp()
    sup = torch.min(ratio * A[:, None],
                    ratio.clamp(1 - eps, 1 + eps) * A[:, None])
    x = (logp_ref - logp).exp()
    kl = x - (logp_ref - logp) - 1                  # k3 por token
    por_token = sup - beta * kl
    por_resp = (por_token * mask).sum(1) / mask.sum(1)   # 1/|o_i| Σ_t
    return -por_resp.mean(), ratio, kl                    # 1/G Σ_i, y signo

loss, ratio, kl = perdida_grpo(logp, logp_old, logp_ref, A, mask)
recortados = ((ratio - 1).abs() > 0.2) & (mask > 0)
print(f"pérdida {loss.item():.3f}")
print(f"tokens recortados {int(recortados.sum())} de {int(mask.sum())}")
print(f"KL promedio {(kl * mask).sum() / mask.sum():.4f}")
# <<<
