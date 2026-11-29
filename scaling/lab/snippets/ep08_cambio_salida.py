import torch

torch.manual_seed(0)

# >>>
def cambio_de_salida(ancho, lr=1e-3):
    capa = torch.nn.Linear(ancho, ancho, bias=False)
    x = torch.randn(1, ancho)               # una entrada, |xᵢ| ≈ 0,8
    opt = torch.optim.Adam(capa.parameters(), lr=lr)
    W0, y0 = capa.weight.detach().clone(), capa(x).detach()
    (capa(x) ** 2).sum().backward()         # una pérdida cualquiera
    opt.step()                              # un paso de Adam
    dW = (capa.weight.detach() - W0).abs().mean().item()
    return dW, (capa(x).detach() - y0).abs().mean().item()

for ancho in [64, 256, 1024]:
    dW, dy = cambio_de_salida(ancho)
    print(f"ancho {ancho:4d}: |ΔW| = {dW:.4f}   |Δy| = {dy:.3f}")
# <<<
