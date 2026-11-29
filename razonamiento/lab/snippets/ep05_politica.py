import torch
torch.manual_seed(0)
# >>>
respuestas = ["12", "13", "21", "7"]        # candidatas para «7 + 5»
correcta = 0                                 # el verificador sabe cuál es
theta = torch.tensor([0.0, 1.0, 0.5, -0.5])  # logits: los parámetros
pi = torch.softmax(theta, dim=0)             # la policy
print("π:", "  ".join(f"{r}:{p:.2f}" for r, p in zip(respuestas, pi)))

a = torch.multinomial(pi, 8, replacement=True)   # 8 muestras
r = (a == correcta).float()                      # reward 0 o 1
print("muestras:", " ".join(respuestas[i] for i in a.tolist()))
print("rewards: ", " ".join(f"{x:.0f}" for x in r.tolist()))
print(f"J = π(12) = {pi[correcta]:.2f}   promedio de las 8: {r.mean():.2f}")
# <<<
