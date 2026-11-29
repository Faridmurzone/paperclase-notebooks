"""ep01: memoria de la KV cache contra un estado de tamaño fijo del mismo ancho (cuenta, con las medidas de pythia-160m)."""
# >>>
capas, d, bytes_float = 12, 768, 4                 # pythia-160m en float32
kv_por_token = 2 * capas * d * bytes_float         # una key y un value por capa
estado = capas * d * bytes_float                   # un vector de d por capa

def legible(b):
    for u in ["B", "KiB", "MiB", "GiB"]:
        if b < 1024: return f"{b:7.1f} {u}"
        b /= 1024
for n in [1_000, 100_000, 1_000_000]:
    print(f"n={n:9,d}  cache {legible(kv_por_token * n)}"
          f"  estado {legible(estado)}")
# <<<
