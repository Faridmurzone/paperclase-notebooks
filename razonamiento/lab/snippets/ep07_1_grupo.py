import torch
# >>>
# G = 8 respuestas a la MISMA pregunta; reward = acierto + 0.5·formato
r = torch.tensor([1.5, 0.5, 0.5, 0.0, 1.5, 0.5, 0.0, 0.5])

media = r.mean()
desvio = r.std()                          # desvío estándar del grupo
A = (r - media) / (desvio + 1e-4)         # ventaja relativa al grupo

print(f"media {media:.3f}   desvío {desvio:.3f}")
print("A:", A.numpy().round(2))
print(f"suma de las A: {A.sum():.4f}")
# <<<
