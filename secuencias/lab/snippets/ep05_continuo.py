"""ep05: el SSM continuo más chico: un solo número de estado, h′(t) = a·h(t) + b·x(t). Respuesta a un pulso."""
import math

# >>>
print("           h(1)   h(5)  h(10)")
b = 1.0
for a in [-1.0, -0.2]:                 # a < 0: el estado decae solo
    # después de un pulso, h(t) = b · e^{a t}: cuánto queda del pulso
    quedan = [b * math.exp(a * t) for t in [1, 5, 10]]
    vida_media = math.log(2) / -a       # tiempo hasta quedar la mitad
    print(f"a = {a} ", " ".join(f"{v:.3f}" for v in quedan),
          f"  vida media {vida_media:.2f}")
# <<<
