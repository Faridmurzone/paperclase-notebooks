"""ep01: la cuenta de la atención al generar n tokens, con las medidas de pythia-160m."""
# >>>
capas, heads, d_head = 12, 12, 64           # pythia-160m

def productos_qk(n):                        # 1 + 2 + … + n
    return n * (n + 1) // 2

for n in [1_000, 2_000, 4_000, 8_000]:
    p = productos_qk(n) * capas * heads
    print(f"n={n:5d}  productos q·k: {p / 1e9:6.2f} mil millones"
          f"  (×{p / (productos_qk(1_000) * capas * heads):4.1f})")
# <<<
