"""ep09: cuánta memoria del KV cache se usa de verdad si cada pedido reserva su máximo de antemano."""
import random

random.seed(0)
MAX_LEN, BLOQUE = 2048, 16
# 100 pedidos sintéticos: prompt de 20 a 400 tokens, respuesta de 10 a 800 tokens
pedidos = [(random.randint(20, 400), random.randint(10, 800)) for _ in range(100)]

# >>>
# foto en un instante: cada pedido va por una fracción al azar de su respuesta
usados, reserva, paginas = 0, 0, 0
for prompt, respuesta in pedidos:
    hechos = prompt + int(random.random() * respuesta)  # tokens en el cache hoy
    usados += hechos
    reserva += MAX_LEN                      # contiguo: se reserva el máximo
    paginas += -(-hechos // BLOQUE) * BLOQUE  # páginas de 16: ceil(hechos/16)·16
print(f"tokens guardados: {usados}")
print(f"contigua {MAX_LEN}: {reserva}, usa {usados/reserva:.1%}")
print(f"páginas de {BLOQUE}: {paginas}, usa {usados/paginas:.1%}")
print(f"sobra por pedido: {(paginas-usados)/len(pedidos):.1f} tokens")
# <<<
