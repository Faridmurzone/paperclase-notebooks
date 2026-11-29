import numpy as np

# >>>
# L(N, D) de Chinchilla, reajustada por Besiroglu et al. 2024
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658
def loss(N, D):
    return E + A / N**a + B / D**b

objetivo = loss(70e9, 1.4e12)               # la loss de Chinchilla
Ns = np.geomspace(5e9, 2e11, 4000)
Ns = Ns[objetivo - E - A / Ns**a > 0]      # los más chicos no llegan nunca
# para cada N, cuántos tokens hacen falta para llegar al objetivo
D_tr = ((objetivo - E - A / Ns**a) / B) ** (-1 / b)
for D_inf in [0, 1e13, 1e14]:               # tokens servidos (supuesto)
    costo = 6 * Ns * D_tr + 2 * Ns * D_inf  # entrenar + servir
    k = np.nanargmin(costo)
    print(f"servir {D_inf:.0e}: N={Ns[k] / 1e9:5.1f} mil M, "
          f"D={D_tr[k] / 1e12:4.1f} billones, D/N={D_tr[k] / Ns[k]:4.0f}")
# <<<
