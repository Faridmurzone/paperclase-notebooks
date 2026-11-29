import numpy as np

rng = np.random.default_rng(1)
x = 2.0 ** np.arange(0, 15)
y = (1.5 + 5.0 * x ** -0.5) * np.exp(0.01 * rng.standard_normal(len(x)))
# >>>
chicos = x <= 256                       # solo los 9 puntos más chicos
lx, ly = np.log10(x[chicos]), y[chicos]

recta = np.polyfit(lx, np.log10(ly), 1)
err = lambda c: np.sum((np.log10(ly - c) - np.polyval(
    np.polyfit(lx, np.log10(ly - c), 1), lx)) ** 2)
c = min(np.arange(0, ly.min(), 0.01), key=err)
p = np.polyfit(lx, np.log10(ly - c), 1)

lejos = 1_000_000                       # 4000 veces más allá del último
print(f"verdad:          {1.5 + 5.0 * lejos ** -0.5:.3f}")
print(f"recta sin piso:  {10 ** np.polyval(recta, np.log10(lejos)):.3f}")
print(f"con piso c={c:.2f}: {c + 10 ** np.polyval(p, np.log10(lejos)):.3f}")
# <<<
