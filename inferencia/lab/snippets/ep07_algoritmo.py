"""ep07: el paso completo de speculative decoding (Algorithm 1 de Leviathan et al.) sobre dos modelos de juguete
con vocabulario de 3 tokens. Como hay solo 27 secuencias de 3 tokens, se puede comparar contra la distribución exacta."""
import itertools
import random

random.seed(0)
V = 3
# «modelos»: la probabilidad del token siguiente depende del último token
P = {0: [0.6, 0.3, 0.1], 1: [0.2, 0.5, 0.3], 2: [0.3, 0.3, 0.4]}   # target
Q = {0: [0.4, 0.4, 0.2], 1: [0.3, 0.3, 0.4], 2: [0.2, 0.5, 0.3]}   # draft
p_fn = lambda pref: P[pref[-1]]
q_fn = lambda pref: Q[pref[-1]]
muestra = lambda dist: random.choices(range(V), weights=dist)[0]

# >>>
def paso_especulativo(pref, p_fn, q_fn, gamma):
    xs, qs = [], []
    for _ in range(gamma):                     # 1) el draft propone gamma tokens
        qs.append(q_fn(pref + xs))
        xs.append(muestra(qs[-1]))
    ps = [p_fn(pref + xs[:i]) for i in range(gamma + 1)]  # 2) target: 1 forward
    for i, x in enumerate(xs):                 # 3) aceptar de izquierda a derecha
        if random.random() > ps[i][x] / qs[i][x]:      # rechazo
            resto = [max(0, a - b) for a, b in zip(ps[i], qs[i])]
            return pref + xs[:i] + [muestra(resto)]   # corregir y cortar
    return pref + xs + [muestra(ps[gamma])]    # todos aceptados: uno de regalo
# <<<

N, LARGO = 100_000, 3
cuenta = {s: 0 for s in itertools.product(range(V), repeat=LARGO)}
for _ in range(N):
    seq = [0]
    while len(seq) < LARGO + 1:
        seq = paso_especulativo(seq, p_fn, q_fn, gamma=2)
    cuenta[tuple(seq[1:LARGO + 1])] += 1
def exacta(s):
    pr, ult = 1.0, 0
    for t in s:
        pr, ult = pr * P[ult][t], t
    return pr
tv = sum(abs(c / N - exacta(s)) for s, c in cuenta.items()) / 2
print(f"27 secuencias, {N} muestras")
print(f"distancia, especulativo: {tv:.4f}")
directo = {s: 0 for s in cuenta}
for _ in range(N):
    seq = [0]
    for _ in range(LARGO):
        seq.append(muestra(p_fn(seq)))
    directo[tuple(seq[1:])] += 1
tv_d = sum(abs(c / N - exacta(s)) for s, c in directo.items()) / 2
print(f"distancia, directo de p: {tv_d:.4f}")
