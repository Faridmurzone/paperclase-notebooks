import numpy as np

# >>>
x = np.array([1, 2, 4, 8, 16, 32])
potencia = 5.0 * x ** -0.5            # ley de potencia: a=5, alfa=0,5
exponencial = 5.0 * np.exp(-0.5 * x)   # para comparar

print("  x   potencia  exponencial")
for i in range(len(x)):
    print(f"{x[i]:>3}   {potencia[i]:8.3f}   {exponencial[i]:10.2e}")
print("cociente al duplicar x:")
print("  potencia   ", np.round(potencia[1:] / potencia[:-1], 3))
print("  exponencial", np.round(exponencial[1:] / exponencial[:-1], 3))
# <<<
