"""ep09: atención leyendo K y V desde páginas sueltas de un pool, contra la versión contigua."""
import torch

torch.manual_seed(0)
BLOQUE, D, N_BLOQUES = 16, 64, 32
T = 37                                     # tokens de esta secuencia
k_cont, v_cont = torch.randn(T, D), torch.randn(T, D)   # el cache «normal»
q = torch.randn(D)                         # la query del token nuevo

# guardar ese cache en páginas desordenadas de un pool compartido
pool_k, pool_v = torch.zeros(N_BLOQUES, BLOQUE, D), torch.zeros(N_BLOQUES, BLOQUE, D)
tabla = [21, 3, 14]                        # ceil(37/16) = 3 páginas
for i in range(T):
    pool_k[tabla[i // BLOQUE], i % BLOQUE] = k_cont[i]
    pool_v[tabla[i // BLOQUE], i % BLOQUE] = v_cont[i]

# >>>
def atencion_paginada(q, pool_k, pool_v, tabla, T):
    idx = torch.tensor(tabla)
    k = pool_k[idx].reshape(-1, D)[:T]     # juntar las páginas, cortar a T
    v = pool_v[idx].reshape(-1, D)[:T]
    a = (k @ q / D ** 0.5).softmax(0)      # un peso por token
    return a @ v

contigua = ((k_cont @ q / D ** 0.5).softmax(0)) @ v_cont
paginada = atencion_paginada(q, pool_k, pool_v, tabla, T)
print("páginas leídas:", tabla, " slots usados:", T, "de", len(tabla) * BLOQUE)
print(f"diferencia máxima: {(paginada - contigua).abs().max():.1e}")
# <<<
