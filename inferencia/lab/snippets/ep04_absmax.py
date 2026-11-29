import torch
torch.set_printoptions(precision=3, sci_mode=False)
# >>>
x = torch.tensor([0.42, -1.30, 0.07, 2.54, -0.66, 0.91, -2.10, 0.15])

s = x.abs().max() / 127                 # escala: el más grande va a 127
q = torch.round(x / s).to(torch.int8)   # enteros de −127 a 127
x_hat = q.float() * s                   # de vuelta a float

print("s     =", round(s.item(), 5))
print("q     =", q.tolist())
print("x_hat =", [round(v, 3) for v in x_hat.tolist()])
err = (x - x_hat).abs().max().item()
print(f"error máx = {err:.5f}  (cota s/2 = {s.item() / 2:.5f})")
# <<<
