import torch
# >>>
x = torch.tensor([0.42, -1.30, 0.07, 2.54, -0.66, 0.91, -2.10, 0.15])
x_out = x.clone()
x_out[3] = 40.0                          # un solo valor gigante

for nombre, v in (("normal", x), ("con outlier", x_out)):
    s = v.abs().max() / 7                # int4 absmax
    q = torch.clamp(torch.round(v / s), -7, 7)
    resto = [i for i in range(8) if i != 3]
    err = (v - q * s).abs()[resto].mean().item()
    print(f"{nombre:12s} s = {s.item():.3f}  q = {q.int().tolist()}")
    print(f"{'':12s} error medio en los otros 7 = {err:.3f}")
# <<<
