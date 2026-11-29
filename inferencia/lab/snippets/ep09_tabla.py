"""ep09: un asignador de páginas de KV cache, como la memoria virtual de un sistema operativo."""
BLOQUE = 4          # tokens por página (vLLM usa 16; acá 4 para que se vea)


class Asignador:
    def __init__(self, n_bloques):
        self.libres = list(range(n_bloques))[::-1]   # pila de páginas libres

    def pedir(self):
        return self.libres.pop()


class Secuencia:
    def __init__(self, nombre):
        self.nombre, self.n, self.tabla = nombre, 0, []

# >>>
def agregar_token(seq, asig):
    if seq.n % BLOQUE == 0:              # la última página está llena
        seq.tabla.append(asig.pedir())   # pedimos una nueva, donde haya
    seq.n += 1

asig = Asignador(n_bloques=12)
a, b, c = Secuencia("A"), Secuencia("B"), Secuencia("C")
# las tres generan intercaladas, como en un servidor
for paso in range(10):
    for seq in (a, b, c)[: 3 if paso < 6 else 2]:   # C termina antes
        agregar_token(seq, asig)
asig.libres += c.tabla[::-1]             # C terminó: devuelve sus páginas
for seq in (a, b, c):
    print(f"{seq.nombre}: {seq.n:2d} tokens -> páginas {seq.tabla}")
print("libres:", sorted(asig.libres))
# <<<
