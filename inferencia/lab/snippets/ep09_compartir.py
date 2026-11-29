"""ep09: compartir las páginas de un prefijo común (system prompt) con conteo de referencias y copy-on-write."""
BLOQUE = 16
libres = list(range(100))[::-1]
refs = {}                                   # página física -> cuántas secuencias la usan


def pedir():
    p = libres.pop()
    refs[p] = 1
    return p


# >>>
prefijo = [pedir() for _ in range(-(-40 // BLOQUE))]   # system prompt: 40 tokens
usuarios = []
for u in range(8):                          # 8 usuarios con el mismo system prompt
    tabla = list(prefijo)                   # copian la TABLA, no el KV
    for p in prefijo:
        refs[p] += 1
    usuarios.append(tabla)

def escribir(tabla):                        # el usuario agrega su primer token
    ultima = tabla[-1]                      # 40 tokens: le quedan 8 slots
    if refs[ultima] > 1:                    # compartida: copy-on-write
        refs[ultima] -= 1
        tabla[-1] = pedir()                 # copia propia (y se copia el KV)

for tabla in usuarios:
    escribir(tabla)
print("refs:", {p: refs[p] for p in prefijo})
print("usuario 0:", usuarios[0])
print("usuario 7:", usuarios[7])
print("páginas:", 100 - len(libres), "en vez de", 8 * len(prefijo))
# <<<
