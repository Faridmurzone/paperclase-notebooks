import torch
torch.manual_seed(0)
V = 64                                       # valores posibles (one-hot)


def ensayo(P, d, n=200):
    K = torch.nn.functional.normalize(torch.randn(n, P, d), dim=-1)   # claves
    v = torch.randint(0, V, (n, P))
    Vh = torch.nn.functional.one_hot(v, V).float()                    # valores
    return K, v, Vh


# >>>
def estado_fijo(K, Vh):          # S = Σᵢ kᵢ vᵢᵀ: d × 64, no crece
    S = K.transpose(1, 2) @ Vh
    return (K @ S).argmax(-1)                # leer: qᵀS con q = cada clave

def atencion(K, Vh, beta=50.0):              # guarda las P claves (KV cache)
    w = torch.softmax(beta * K @ K.transpose(1, 2), dim=-1)
    return (w @ Vh).argmax(-1)

print(f"{'P':>4s}  {'fijo d=16':>9s} {'fijo d=64':>9s} {'atención':>9s}")
for P in [4, 16, 64, 256]:
    acc = []
    for d in [16, 64]:
        K, v, Vh = ensayo(P, d)
        acc.append((estado_fijo(K, Vh) == v).float().mean())
    acc.append((atencion(K, Vh) == v).float().mean())          # d = 64
    print(f"{P:4d}  " + " ".join(f"{a:9.1%}" for a in acc))
# <<<
