# >>>
d, capas, N = 64, 2, 16                      # los modelos del experimento
def numeros_de_estado(tipo, T):              # memoria para seguir generando
    por_capa = {"atención (KV cache)": 2 * d * T,    # key y value por token
                "linear attention": d * d,           # S = Σ φ(k) vᵀ
                "S4D": d * N,                        # d canales × N
                "Mamba": 2 * d * N}[tipo]            # 2d canales × N
    return capas * por_capa

print(f"{'':16s} {'T = 40':>7s} {'T = 100.000':>11s}")
for tipo in ["atención (KV cache)", "linear attention", "S4D", "Mamba"]:
    print(f"{tipo.replace(' cache', ''):16s} {numeros_de_estado(tipo, 40):7,d}"
          f" {numeros_de_estado(tipo, 100_000):11,d}")
# <<<
