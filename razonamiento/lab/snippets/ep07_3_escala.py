import torch
def ventaja(r):
    return (r - r.mean()) / (r.std() + 1e-4)
# >>>
casos = {
    "mixto":      torch.tensor([1.5, 0.5, 0.0, 0.5]),
    "mixto × 10": torch.tensor([15., 5., 0., 5.]),
    "todos mal":  torch.tensor([0.0, 0.0, 0.0, 0.0]),
    "todos bien": torch.tensor([1.5, 1.5, 1.5, 1.5]),
}
for nombre, r in casos.items():
    print(f"{nombre:11} A = {ventaja(r).numpy().round(2)}")
# <<<
