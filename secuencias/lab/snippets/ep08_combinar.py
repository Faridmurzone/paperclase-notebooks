import torch
torch.manual_seed(0)
# >>>
def combinar(izq, der):          # primero izq, después der
    a1, b1 = izq
    a2, b2 = der                 # a₂(a₁h + b₁) + b₂
    return a1 * a2, a2 * b1 + b2

e1, e2, e3 = (0.5, 1.0), (0.9, 2.0), (0.0, 3.0)
print("e1∘e2      =", combinar(e1, e2))
print("(e1∘e2)∘e3 =", combinar(combinar(e1, e2), e3))
print("e1∘(e2∘e3) =", combinar(e1, combinar(e2, e3)))
a, b = torch.rand(64), torch.randn(64)            # 64 pasos al azar
lineal = (a[0], b[0])
for t in range(1, 64):                             # de izquierda a derecha
    lineal = combinar(lineal, (a[t], b[t]))
pares = list(zip(a, b))
while len(pares) > 1:                    # de a pares, como un árbol
    pares = [combinar(pares[i], pares[i + 1])
             for i in range(0, len(pares), 2)]
print(f"lineal vs árbol: {abs(lineal[1] - pares[0][1]):.1e}")
# <<<
