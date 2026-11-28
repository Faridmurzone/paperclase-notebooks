"""Documentos largos y chunking para ep07–ep10. Dueño: rag-b. Lee _corpus/_encoder/_respuestas, no los modifica.

Las empresas no guardan 167 fichas sueltas: guardan pocos documentos largos (el manual de políticas, el catálogo).
LARGOS junta los documentos del corpus por tipo, en el orden del corpus, como capítulos de 10 documentos largos:
  políticas, catálogo de modelos, códigos de error, repuestos, locales, y los 5 manuales (que ya eran largos).
Cada palabra recuerda de qué documento original viene, para saber si un chunk trae la respuesta.
"""
import hashlib
import os
import re
import tempfile

import numpy as np
from _corpus import DOCS, POR_ID, texto_doc
from _encoder import DATOS, embeber
from _respuestas import variantes

_NOMBRE = {"politica": "Manual de políticas", "modelo": "Catálogo de bicis", "error": "Códigos de error",
           "repuesto": "Lista de repuestos", "local": "Directorio de locales"}


def _largos():
    largos = []
    for tipo, titulo in _NOMBRE.items():
        largos.append(dict(titulo=titulo, docs=[d["id"] for d in DOCS if d["tipo"] == tipo]))
    for d in DOCS:
        if d["tipo"] == "manual":
            largos.append(dict(titulo=d["titulo"], docs=[d["id"]]))
    for L in largos:
        palabras, origen = [], []
        for i in L["docs"]:
            w = texto_doc(POR_ID[i]).split()
            palabras += w
            origen += [i] * len(w)
        L["palabras"], L["origen"] = palabras, origen
    return largos


LARGOS = _largos()
DONDE = {i: (k, L["origen"].index(i)) for k, L in enumerate(LARGOS) for i in L["docs"]}  # doc → (largo, 1ª palabra)


def respuesta_en(p):
    """(índice del documento largo, conjunto de posiciones de palabra donde está la respuesta de p)."""
    d = POR_ID[p["doc"]]
    texto = texto_doc(d)
    k, ini = DONDE[d["id"]]
    cuerpo = len(d["titulo"]) + 2          # buscar en el texto, no en el título
    pos = set()
    for grupo in variantes(p):
        hallados = [(x, len(v)) for v in grupo for x in [texto.lower().find(v.lower(), cuerpo)] if x >= 0]
        c, largo = min(hallados)
        primera = len(texto[:c].split()) - (0 if texto[:c].endswith(" ") or c == 0 else 1)
        ultima = len(texto[:c + largo].split()) - 1
        pos.update(ini + w for w in range(primera, ultima + 1))   # todas las palabras de la variante
    return k, pos


def partir(palabras, tam, solape):
    """Ventanas de tam palabras que avanzan tam − solape: [(inicio, fin), …]."""
    paso, out = tam - solape, []
    for a in range(0, len(palabras), paso):
        out.append((a, min(a + tam, len(palabras))))
        if a + tam >= len(palabras):
            break
    return out


def embeber_cache(textos):
    """embeber() de _encoder con caché en lab/datos (clave = hash de los textos)."""
    h = hashlib.sha256("\x00".join(textos).encode()).hexdigest()[:16]
    ruta = os.path.join(DATOS, f"emb_chunks_{h}.npy")
    if os.path.exists(ruta):
        return np.load(ruta)
    E = embeber(textos)
    fd, tmp = tempfile.mkstemp(dir=DATOS, suffix=".npy")
    with os.fdopen(fd, "wb") as f:
        np.save(f, E)
    os.replace(tmp, ruta)
    return E


def chunks_fijos(tam, solape):
    """[(largo, inicio, fin)] con ventanas fijas de palabras sobre cada documento largo."""
    return [(i, a, b) for i, L in enumerate(LARGOS) for a, b in partir(L["palabras"], tam, solape)]


def chunks_secciones():
    """Un chunk por sección: corta donde cambia el documento original."""
    ch = []
    for i, L in enumerate(LARGOS):
        o, a = L["origen"], 0
        for b in range(1, len(o) + 1):
            if b == len(o) or o[b] != o[a]:
                ch.append((i, a, b))
                a = b
    return ch


def texto_chunk(c):
    i, a, b = c
    texto = " ".join(LARGOS[i]["palabras"][a:b])
    titulo = LARGOS[i]["titulo"] + "."
    return texto if texto.startswith(titulo) else titulo + " " + texto


def contexto(orden, chunks, B):
    """Recorre los chunks en el orden del ranking y junta hasta B palabras: [(largo, inicio, fin)] recortados."""
    out, resto = [], B
    for j in orden:
        i, a, b = chunks[j]
        b = min(b, a + resto)
        out.append((i, a, b))
        resto -= b - a
        if resto <= 0:
            break
    return out


def trae_respuesta(ctx, r):
    """¿Las palabras de la respuesta r = (largo, posiciones) están todas dentro del contexto?"""
    cubre = {x for i, a, b in ctx if i == r[0] for x in range(a, b)}
    return r[1] <= cubre
