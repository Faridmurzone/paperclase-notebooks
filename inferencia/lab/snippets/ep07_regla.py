"""ep07: la regla de aceptación de speculative decoding con distribuciones de juguete de 4 tokens."""
import torch

g = torch.Generator().manual_seed(0)
N = 200_000
p = torch.tensor([0.50, 0.30, 0.15, 0.05])    # modelo grande (target)
q = torch.tensor([0.25, 0.45, 0.25, 0.05])    # draft model
# >>>
x = torch.multinomial(q, N, replacement=True, generator=g)   # el draft propone
r = torch.rand(N, generator=g)
acepta = r < (p[x] / q[x]).clamp(max=1)        # aceptar con min(1, p/q)
resto = (p - q).clamp(min=0)
resto = resto / resto.sum()                    # norm(max(0, p - q))
nuevo = torch.multinomial(resto, N, replacement=True, generator=g)
salida = torch.where(acepta, x, nuevo)         # si rechaza, sale del resto

emp = torch.bincount(salida, minlength=4) / N
directo = torch.bincount(torch.multinomial(p, N, True, generator=g), minlength=4) / N
print("p (target)  :", [round(v, 3) for v in p.tolist()])
print("especulativo:", [round(v, 3) for v in emp.tolist()])
print("directo de p:", [round(v, 3) for v in directo.tolist()])
print(f"aceptadas: {acepta.float().mean():.3f}   suma min(p,q): {torch.minimum(p, q).sum():.3f}")
# <<<
