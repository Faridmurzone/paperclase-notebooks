import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# >>>
def partir(palabras, tam, solape):
    paso, out = tam - solape, []          # cuánto avanza cada ventana
    for a in range(0, len(palabras), paso):
        out.append((a, min(a + tam, len(palabras))))
        if a + tam >= len(palabras):      # la última ya llegó al final
            break
    return out

frase = "la bici avanza a paso de caminata hasta 6 km/h".split()
for tam, solape in [(4, 0), (4, 2)]:
    print(f"tam={tam} solape={solape}:")
    for a, b in partir(frase, tam, solape):
        print("   ", " ".join(frase[a:b]))
# <<<
