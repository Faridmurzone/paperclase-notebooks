"""ep01: generar con atención, un token por vez, con una KV cache de juguete (d = 4)."""
import torch

torch.manual_seed(0)
d = 4
Wq, Wk, Wv = (torch.randn(d, d) for _ in range(3))
# >>>
K_cache, V_cache = [], []                 # lo que se guarda de cada token
productos = 0
for t in range(1, 7):                     # seis tokens, de a uno
    x = torch.randn(d)                    # el vector del token nuevo
    q, k, v = Wq @ x, Wk @ x, Wv @ x
    K_cache.append(k); V_cache.append(v)  # la cache crece un renglón
    K, V = torch.stack(K_cache), torch.stack(V_cache)
    s = K @ q / d ** 0.5                  # q contra TODAS las keys
    a = s.softmax(-1)
    salida = a @ V                        # promedio pesado de values
    productos += len(s)
    print(f"token {t}: cache {tuple(K.shape)}  q·k {len(s)}  total {productos}")
# <<<
