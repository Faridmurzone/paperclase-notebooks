import torch
torch.manual_seed(0)
G = 4
r = torch.tensor([1.5, 0.5, 0.0, 0.5])
# >>>
media = r.mean()
b_otras = (r.sum() - r) / (G - 1)          # baseline de ep06: las otras G−1

con_media = r - media                       # lo que resta GRPO
dejar_uno = r - b_otras                     # leave-one-out
print("r − media:  ", con_media.numpy().round(3))
print("r − b_otras:", dejar_uno.numpy().round(3))
print("cociente:   ", (con_media / dejar_uno).numpy().round(3))
print(f"(G − 1) / G = {(G - 1) / G:.3f}")
# <<<
