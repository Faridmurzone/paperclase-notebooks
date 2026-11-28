"""Encoder, BM25 y métricas compartidos por la serie «Embeddings y RAG». Dueño: agente de ep01–ep05.
API CONGELADA en cuanto otro episodio la use.

Uso desde un snippet (se corren con `python -I`, así que el path se agrega a mano):
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _corpus import DOCS, PREGUNTAS, texto_doc
    from _encoder import embeber, embeddings_corpus, BM25, ranking_denso, recall_at_k

Encoder: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 cargado con transformers (SIN la librería
sentence-transformers): tokens (SentencePiece, vocabulario de 250.037) → transformer (12 capas, d = 384) → mean pooling
con la attention mask → normalización L2 (el modelo original no normaliza: la agregamos para que coseno = producto punto).
    max_length = 128, igual que `max_seq_length` del sentence_bert_config.json del modelo: lo que pase de 128
    tokens se corta (importa en los documentos "manual").
    Corre en CPU (determinista).

embeddings_corpus(): embeddings de texto_doc(d) para todo DOCS, cacheados en lab/datos/emb_mml12_<firma>.npy
    (la firma combina el corpus y el modelo: si cambia algo, se recalcula; se escribe con archivo temporal + os.replace).

BM25 (Robertson y Zaragoza, 2009), escrito a mano:
    tokenizar: minúsculas y regex [a-z0-9áéíóúüñ]+(?:[-.,][a-z0-9áéíóúüñ]+)*  → "E-417" queda como un token
               "e-417", "QX-418" como "qx-418", "27,5" como "27,5". Sin stemming ni stopwords (a propósito: simple).
    score(q, d) = Σ_{t ∈ q} IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
    IDF(t) = ln( (N − n(t) + 0.5) / (n(t) + 0.5) + 1 )    (la variante de Lucene: nunca negativa)
    k1 = 1.2, b = 0.75 por defecto.
"""
import hashlib
import os
import re
import tempfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.normpath(os.path.join(AQUI, "..", "datos"))
MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_LEN = 128
_cache = {}


def cargar():
    """(tokenizer, modelo) del encoder, una sola vez por proceso."""
    if "m" not in _cache:
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.manual_seed(0)
        tok = AutoTokenizer.from_pretrained(MODELO)
        mod = AutoModel.from_pretrained(MODELO).eval()
        _cache["m"] = (tok, mod)
    return _cache["m"]


def embeber(textos, batch=64, max_length=MAX_LEN):
    """Lista de textos → np.ndarray (n, 384) float32, cada fila de norma 1 (mean pooling + L2)."""
    import torch
    tok, mod = cargar()
    out = []
    for i in range(0, len(textos), batch):
        b = tok(list(textos[i:i + batch]), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            h = mod(**b).last_hidden_state                      # (B, T, 384)
        m = b["attention_mask"].unsqueeze(-1).float()            # (B, T, 1): 1 = token real, 0 = padding
        e = (h * m).sum(1) / m.sum(1)                            # promedio solo de tokens reales
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(out).astype(np.float32)


def embeddings_corpus():
    """Embeddings de todo DOCS (n × 384), cacheados en lab/datos/."""
    from _corpus import DOCS, firma, texto_doc
    clave = hashlib.sha256(f"{MODELO}|{MAX_LEN}|{firma()}".encode()).hexdigest()[:12]
    ruta = os.path.join(DATOS, f"emb_mml12_{clave}.npy")
    if os.path.exists(ruta):
        return np.load(ruta)
    E = embeber([texto_doc(d) for d in DOCS])
    os.makedirs(DATOS, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=DATOS, suffix=".npy")
    with os.fdopen(fd, "wb") as f:
        np.save(f, E)
    os.replace(tmp, ruta)
    return E


TOKEN = re.compile(r"[a-z0-9áéíóúüñ]+(?:[-.,][a-z0-9áéíóúüñ]+)*")


def tokenizar(texto):
    return TOKEN.findall(texto.lower())


class BM25:
    """BM25 a mano. docs: lista de strings. buscar(q) → np.ndarray de scores, uno por documento."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenizar(d) for d in docs]
        self.N = len(docs)
        self.largo = np.array([len(t) for t in self.toks], dtype=float)
        self.avgdl = self.largo.mean()
        self.tf = []
        df = {}
        for t in self.toks:
            c = {}
            for w in t:
                c[w] = c.get(w, 0) + 1
            self.tf.append(c)
            for w in c:
                df[w] = df.get(w, 0) + 1
        self.df = df

    def idf(self, w):
        n = self.df.get(w, 0)
        return float(np.log((self.N - n + 0.5) / (n + 0.5) + 1.0))

    def buscar(self, consulta):
        s = np.zeros(self.N)
        norm = self.k1 * (1 - self.b + self.b * self.largo / self.avgdl)
        for w in tokenizar(consulta):
            if w not in self.df:
                continue
            tf = np.array([c.get(w, 0) for c in self.tf], dtype=float)
            s += self.idf(w) * tf * (self.k1 + 1) / (tf + norm)
        return s


def ranking_denso(Q, E):
    """Q (nq, d), E (nd, d), ambos normalizados → índices de documentos ordenados por coseno, (nq, nd)."""
    return np.argsort(-(Q @ E.T), axis=1, kind="stable")


def ranking_bm25(bm25, consultas):
    return np.argsort(-np.stack([bm25.buscar(q) for q in consultas]), axis=1, kind="stable")


def recall_at_k(ranking, oro, k):
    """ranking (nq, nd) de índices; oro: lista de índices correctos (uno por pregunta). Fracción con el correcto en el top-k."""
    return float(np.mean([o in r[:k] for r, o in zip(ranking, oro)]))
