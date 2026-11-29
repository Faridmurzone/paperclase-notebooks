import torch
# >>>
# después de una activación tipo SiLU: casi todo positivo
a = torch.tensor([0.05, 0.40, 1.10, -0.25, 2.30, 0.75, 1.60, 3.20])

s_sim = a.abs().max() / 7                         # absmax: −7..7
q_sim = torch.round(a / s_sim)
s = (a.max() - a.min()) / 15                      # asimétrico: 0..15
z = torch.round(-a.min() / s)                     # punto cero
q = torch.clamp(torch.round(a / s) + z, 0, 15)

print("absmax  q =", q_sim.int().tolist(), " casi no usa −7..−1")
print("zero-pt q =", q.int().tolist(), " usa 0..15, z =", int(z))
for nombre, rec in (("absmax ", q_sim * s_sim), ("zero-pt", (q - z) * s)):
    print(f"{nombre} error medio = {(a - rec).abs().mean().item():.4f}")
# <<<
