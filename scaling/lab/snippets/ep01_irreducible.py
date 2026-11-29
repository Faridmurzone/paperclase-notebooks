import numpy as np

# >>>
rng = np.random.default_rng(1)
x = 2.0 ** np.arange(0, 15)                  # 1 ... 16 384
y = 1.5 + 5.0 * x ** -0.5                    # piso c = 1,5 que no se puede bajar
y = y * np.exp(0.01 * rng.standard_normal(len(x)))

recta = np.polyfit(np.log10(x), np.log10(y), 1)       # ignorando el piso
print(f"recta sin piso: alfa = {-recta[0]:.3f}")

def error(c):                                # probar un piso c y ajustar la recta
    p = np.polyfit(np.log10(x), np.log10(y - c), 1)
    return np.sum((np.log10(y - c) - np.polyval(p, np.log10(x))) ** 2), p

pisos = np.arange(0.0, y.min(), 0.01)          # pisos posibles: debajo del mínimo
mejor = min(pisos, key=lambda c: error(c)[0])
p = error(mejor)[1]
print(f"con piso:       c = {mejor:.2f}, alfa = {-p[0]:.3f}, a = {10**p[1]:.2f}")
# <<<
