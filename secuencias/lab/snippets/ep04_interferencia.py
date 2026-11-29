"""ep04: guardar P pares clave→valor en una sola matriz S = Σ k vᵀ y recuperarlos; contra buscar con softmax."""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
d = 64
# >>>
def recuperar(P):
    K = F.normalize(torch.randn(P, d), dim=-1)    # claves al azar, norma 1
    V = torch.randn(P, d)                          # valores
    S = K.T @ V                                    # memoria lineal: d × d
    lineal = K @ S                                 # kᵢᵀ S para cada i
    soft = (20 * K @ K.T).softmax(-1) @ V          # atención con softmax
    cos = lambda A: F.cosine_similarity(A, V, dim=-1).mean().item()
    return cos(lineal), cos(soft)

print("   P  lineal  softmax  teoría")
for P in [4, 16, 64, 256, 1024]:
    lin, soft = recuperar(P)
    teoria = (1 + (P - 1) / d) ** -0.5
    print(f"{P:4d}  {lin:6.2f}  {soft:7.2f}  {teoria:6.2f}")
# <<<
