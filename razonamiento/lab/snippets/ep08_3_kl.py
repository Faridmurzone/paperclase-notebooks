import torch
torch.manual_seed(0)
pi = torch.tensor([0.5, 0.3, 0.15, 0.05])    # política entrenada
ref = torch.tensor([0.4, 0.4, 0.1, 0.1])     # modelo de referencia
# >>>
exacta = (pi * (pi / ref).log()).sum()       # KL(π ‖ ref), sumando todo

a = torch.multinomial(pi, 100_000, replacement=True)   # tokens muestreados de π
x = ref[a] / pi[a]                           # ref/π en cada token
k1 = -x.log()                                # log(π/ref)
k3 = x - x.log() - 1                         # el estimador de GRPO

print(f"KL exacta     {exacta:.4f}")
print(f"k1: promedio {k1.mean():.4f}  negativos {(k1 < 0).float().mean():.0%}")
print(f"k3: promedio {k3.mean():.4f}  negativos {(k3 < 0).float().mean():.0%}")
print(f"desvío k1 {k1.std():.3f}   desvío k3 {k3.std():.3f}")
# <<<
