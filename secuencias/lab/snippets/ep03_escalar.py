"""ep03: un producto de muchos factores iguales: se apaga, se queda o explota."""
# >>>
print("          w^10        w^20        w^50")
for w in [0.5, 0.9, 1.0, 1.1, 1.5]:
    fila = "  ".join(f"{w ** t:10.3g}" for t in [10, 20, 50])
    print(f"w = {w}  {fila}")
# <<<
