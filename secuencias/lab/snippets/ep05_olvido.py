"""ep05: el kernel de un estado que decae: cuánto pesa un token de hace j pasos, |Kⱼ| ∝ Āʲ."""
import math

delta = 0.1
# >>>
js = [10, 100, 1_000, 10_000]
print("log₁₀ Āʲ, j =".rjust(19), " ".join(f"{j:>6}" for j in js))
for a in [-1.0, -0.1, -0.01]:
    a_bar = math.exp(delta * a)              # Ā = e^{Δa}
    logs = [j * math.log10(a_bar) for j in js]
    print(f"a={a:5}  Ā={a_bar:.4f}".ljust(19),
          " ".join(f"{v:6.1f}" for v in logs))
# <<<
