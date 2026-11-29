"""Configs de los experimentos de ep04 (forma a N fijo) y ep05 (datos), compartidas por lab/preparar_ep04.py,
lab/preparar_ep05.py y los snippets que leen sus resultados del caché de _escala."""
import _escala as E

# ep04: la misma N (~790 mil) repartida en formas distintas, con la receta del barrido principal
FORMAS_EP04 = [(1, 256, 4), (2, 180, 4), (4, 128, 4), (8, 90, 3), (16, 64, 4)]
CFG_EP04 = [E.cfg_barrido(*f) for f in FORMAS_EP04]

# ep05: modelo fijo, datos variables
TRAIN = 9_600_000                 # ≈ todo el train (9,63 M de bytes)
MODELO_EP05 = dict(n_layer=4, d_model=128, n_head=4, lr=0.0015, evals=40)
MODELO_EP05_GRANDE = dict(n_layer=6, d_model=176, n_head=4, lr=0.0015, evals=40)


def cfg_frescos(D, modelo=MODELO_EP05):
    """D bytes únicos, vistos ≈ una vez."""
    return dict(modelo, tokens=D, unicos=D)


def cfg_repetidos(unicos, total=TRAIN, modelo=MODELO_EP05):
    """`unicos` bytes únicos repetidos hasta ver `total` (≈ total/unicos epochs)."""
    return dict(modelo, tokens=total, unicos=unicos)


FRESCOS = [cfg_frescos(D) for D in (600_000, 1_200_000, 2_400_000, 4_800_000, TRAIN)]
REPETIDOS = [cfg_repetidos(TRAIN // k) for k in (1, 2, 4, 8, 16, 32, 64)]
REPETIDOS_GRANDE = [cfg_repetidos(TRAIN // k, modelo=MODELO_EP05_GRANDE) for k in (1, 4, 16, 64)]
