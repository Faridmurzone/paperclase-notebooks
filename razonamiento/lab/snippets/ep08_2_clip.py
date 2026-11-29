import torch
# >>>
def termino(ratio, A, eps=0.2):
    return torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A)

for A in [+1.0, -1.0]:
    print(f"A = {A:+.0f}")
    for r0 in [0.7, 1.0, 1.3]:
        ratio = torch.tensor(r0, requires_grad=True)
        t = termino(ratio, A)
        t.backward()
        print(f"  ratio {r0}  término {t.item():+.2f}"
              f"  grad {ratio.grad.item():+.0f}")
# <<<
