import torch
# >>>
a = torch.tensor([0.5, 0.9, 0.0, 1.0, 0.5, 0.9, 1.0, 0.5])  # se conserva
b = torch.tensor([1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 2.0, 1.0])  # entra
h, hs = 0.0, []
for t in range(len(a)):  # espera al paso anterior
    h = a[t] * h + b[t]
    hs.append(round(float(h), 3))
print("h:", hs)
# <<<
