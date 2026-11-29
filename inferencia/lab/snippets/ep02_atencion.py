import torch
torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)
# >>>
d, T = 4, 5                                   # juguete: 5 tokens ya vistos
K_cache = torch.randn(T, d)                   # una fila por token pasado
V_cache = torch.randn(T, d)

x_nuevo = torch.randn(1, d)                   # el token que acaba de salir
W_q, W_k, W_v = (torch.randn(d, d) for _ in range(3))
q = x_nuevo @ W_q                             # [1, d]
K = torch.cat([K_cache, x_nuevo @ W_k])       # [T+1, d]: se agrega UNA fila
V = torch.cat([V_cache, x_nuevo @ W_v])

pesos = torch.softmax(q @ K.T / d ** 0.5, dim=-1)   # [1, T+1]
salida = pesos @ V                                   # [1, d]
print("pesos:", [round(p, 2) for p in pesos[0].tolist()])
print("suma de pesos:", round(pesos.sum().item(), 3))
print("salida", tuple(salida.shape), ":")
print([round(v, 2) for v in salida[0].tolist()])
# <<<
