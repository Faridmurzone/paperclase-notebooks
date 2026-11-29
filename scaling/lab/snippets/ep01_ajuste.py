import numpy as np

# >>>
rng = np.random.default_rng(0)
x = 2.0 ** np.arange(0, 11)                  # 1, 2, 4, ..., 1024
y = 5.0 * x ** -0.5                          # la ley "verdadera": a=5, alfa=0,5
y = y * np.exp(0.03 * rng.standard_normal(len(x)))   # ruido de medición

pend, ordenada = np.polyfit(np.log10(x), np.log10(y), 1)
print(f"pendiente = {pend:.3f}  ->  alfa = {-pend:.3f}")
print(f"ordenada  = {ordenada:.3f}  ->  a = 10^{ordenada:.3f} = {10**ordenada:.2f}")
for xi in [1, 32, 1024]:
    print(f"x={xi:>5}: medido {y[x == xi][0]:.3f}  ley {10**ordenada * xi**pend:.3f}")
res = np.log10(y) - (ordenada + pend * np.log10(x))  # residuos
print("residuos (milésimas):", np.round(1000 * res).astype(int))
# <<<
