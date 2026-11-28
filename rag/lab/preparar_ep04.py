"""ep04 — entrena un encoder chico DESDE CERO con contrastive learning (in-batch negatives) sobre el corpus sintético.

Datos de entrenamiento: SOLO los documentos (nunca las 101 preguntas de evaluación). Para catálogo, códigos de error,
repuestos y locales se arman consultas cortas con plantillas DISTINTAS de las de evaluación ("ficha QX-745",
"solución para E-714"); para políticas y manuales, una oración al azar contra el resto del documento (inverse cloze).
Las 101 preguntas solo se usan para medir recall@k después de cada epoch.

Encoder mínimo (Bolsa): tokenizer del encoder multilingüe (solo para cortar en SentencePiece) → tabla de embeddings
PROPIA, al azar, de 250002 × 64 → mean pooling con la mask → normalizar. Sin transformer: con tan pocos datos, una capa de transformer
(EncoderTF, guardado para comparar) rindió peor. Pérdida InfoNCE con τ = 0,05. CPU, semilla fija; ~3 s.

Uso: lab/.venv/bin/python -I lab/preparar_ep04.py  → lab/datos/ep04_curva.json (recall por epoch, ambos encoders)
"""
import json
import os
import random
import re
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from _corpus import DOCS, PREGUNTAS, texto_doc  # noqa: E402
from _encoder import cargar, ranking_denso, recall_at_k  # noqa: E402

DATOS = os.path.join(AQUI, "datos")
SEMILLA, D, EPOCHS, BATCH, TAU, LR, MAXLEN = 0, 64, 60, 64, 0.05, 5e-3, 96


class Bolsa(nn.Module):
    """ids → tabla propia (al azar) → mean pooling con la mask → largo 1. El encoder del episodio."""

    def __init__(self, vocab=250002, d=D):
        super().__init__()
        self.tabla = nn.Embedding(vocab, d)

    def forward(self, ids, mask):
        m = mask.unsqueeze(-1).float()
        return F.normalize((self.tabla(ids) * m).sum(1) / m.sum(1), dim=-1)


class EncoderTF(nn.Module):
    """Variante con 1 capa de transformer (d = 64, 4 heads), solo para comparar."""

    def __init__(self, vocab=250002, d=D, maxlen=MAXLEN):
        super().__init__()
        self.tabla = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.capa = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=4 * d, dropout=0.1, batch_first=True)

    def forward(self, ids, mask):
        x = self.tabla(ids) + self.pos(torch.arange(ids.shape[1]))
        h = self.capa(x, src_key_padding_mask=(mask == 0))
        m = mask.unsqueeze(-1).float()
        return F.normalize((h * m).sum(1) / m.sum(1), dim=-1)


def oraciones(texto):
    return [s for s in re.split(r"(?<=[.!?])\s+", texto) if s.strip()]


# Consultas sintéticas de ENTRENAMIENTO, con plantillas distintas de las de las 101 preguntas de evaluación.
_PL = {
    "modelo": ["ficha {cod}", "contame de la {nom}", "{cod} {nom} bici {tipo}", "{cod} cuadro y ruedas", "detalles de la bici {nom}"],
    "error": ["{cod} en pantalla", "problema del {comp} {cod}", "solución para {cod}", "código del display {cod}"],
    "repuesto": ["{cod} precio", "comprar {pieza}", "{cod} {pieza}", "stock de {pieza}"],
    "local": ["horarios {nom}", "servicios del {nom}", "retirar en el {nom}"],
}


def campos(d):
    t = d["texto"]
    if d["tipo"] == "modelo":
        m = re.match(r"La (QX-\d+) (\S+) es una bicicleta (.+?) pensada", t)
        return dict(cod=m[1], nom=m[2], tipo=m[3])
    if d["tipo"] == "error":
        m = re.search(r"el error (E-\d+), el (.+?) (?:no envía|informa|se está|detectó|perdió)", t)
        return dict(cod=m[1], comp=m[2])
    if d["tipo"] == "repuesto":
        m = re.match(r"El repuesto (SP-\d+) es: (.+?)\. Es compatible", t)
        return dict(cod=m[1], pieza=m[2])
    if d["tipo"] == "local":
        return dict(nom=d["titulo"].lower())
    return None


CAMPOS = [campos(d) for d in DOCS]


def construir_pares(rng):
    """Un par (consulta, documento) por documento y por epoch. Catálogo, errores, repuestos y locales: una consulta
    de plantilla. Políticas y manuales: una oración al azar contra el resto del documento. Nunca las 101 preguntas."""
    pares = []
    for d, c in zip(DOCS, CAMPOS):
        if c is not None:
            q = rng.choice(_PL[d["tipo"]]).format(**c)
            pares.append((q, texto_doc(d)))
        else:
            ors = oraciones(d["texto"])
            i = rng.randrange(len(ors))
            pares.append((ors[i] if len(ors) > 1 else d["titulo"], d["titulo"] + ". " + " ".join(ors[:i] + ors[i + 1:])))
    return pares


def tokenizar(tok, textos):
    b = tok(textos, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
    return b["input_ids"], b["attention_mask"]


def embeber_con(modelo, tok, textos):
    modelo.eval()
    with torch.no_grad():
        out = [modelo(*tokenizar(tok, textos[i:i + 64])) for i in range(0, len(textos), 64)]
    modelo.train()
    return torch.cat(out).numpy()


def perdida_infonce(a, b, tau=TAU):
    S = a @ b.T / tau                      # (B, B): cada fila, una consulta contra todos los positivos del batch
    return F.cross_entropy(S, torch.arange(len(a)))


IDX = {d["id"]: i for i, d in enumerate(DOCS)}
ORO = [IDX[p["doc"]] for p in PREGUNTAS]
TIPOS = ["parafrasis", "codigo", "largo"]


def medir(embeber_fn):
    """recall@1 y @5 en las 101 preguntas, total y por tipo."""
    r = ranking_denso(embeber_fn([p["texto"] for p in PREGUNTAS]), embeber_fn([texto_doc(d) for d in DOCS]))
    out = {"r1": recall_at_k(r, ORO, 1), "r5": recall_at_k(r, ORO, 5)}
    for t in TIPOS:
        sel = [i for i, p in enumerate(PREGUNTAS) if p["tipo"] == t]
        out[t + "1"] = recall_at_k(r[sel], [ORO[i] for i in sel], 1)
    return {k: round(v, 3) for k, v in out.items()}


def entrenar(clase=Bolsa, lr=LR, epochs=EPOCHS, log=True):
    torch.manual_seed(SEMILLA)
    rng = random.Random(SEMILLA)
    tok, _ = cargar()
    modelo = clase()
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr)
    curva = [dict(epoch=0, loss=None, **medir(lambda t: embeber_con(modelo, tok, t)))]
    for ep in range(1, epochs + 1):
        pares = construir_pares(rng)
        rng.shuffle(pares)
        perdidas = []
        for i in range(0, len(pares), BATCH):
            a_txt, b_txt = zip(*pares[i:i + BATCH])
            loss = perdida_infonce(modelo(*tokenizar(tok, list(a_txt))), modelo(*tokenizar(tok, list(b_txt))))
            opt.zero_grad()
            loss.backward()
            opt.step()
            perdidas.append(loss.item())
        curva.append(dict(epoch=ep, loss=round(float(np.mean(perdidas)), 3), **medir(lambda t: embeber_con(modelo, tok, t))))
        if log and ep % 10 == 0:
            print(clase.__name__, curva[-1])
    return modelo, curva


if __name__ == "__main__":
    t0 = time.time()
    _, curva = entrenar(Bolsa)
    _, curva_tf = entrenar(EncoderTF, lr=1e-3)
    os.makedirs(DATOS, exist_ok=True)
    json.dump({"bolsa": curva, "tf": curva_tf}, open(os.path.join(DATOS, "ep04_curva.json"), "w"), indent=1)
    print(f"listo en {time.time() - t0:.0f} s")
