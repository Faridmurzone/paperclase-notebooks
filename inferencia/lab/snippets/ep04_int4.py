import torch
# >>>
x = torch.tensor([0.42, -1.30, 0.07, 2.54, -0.66, 0.91, -2.10, 0.15])

for bits in (8, 4, 3):
    qmax = 2 ** (bits - 1) - 1          # 127, 7, 3
    s = x.abs().max() / qmax
    q = torch.clamp(torch.round(x / s), -qmax, qmax)
    err = (x - q * s).abs()
    print(f"int{bits}: niveles ±{qmax:3d}  s = {s.item():.4f}"
          f"  error medio = {err.mean().item():.4f}")
print("int4 q =", torch.round(x / (x.abs().max() / 7)).int().tolist())
# <<<
