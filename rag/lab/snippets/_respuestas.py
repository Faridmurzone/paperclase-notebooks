"""Evaluador por coincidencia de texto para ep07–ep10 (rag-b). Lee el campo «respuesta» de _corpus (un string corto que
aparece textual en el documento correcto) y decide si un texto lo contiene. A propósito simple: ep10 mide sus límites.

  normalizar(t): minúsculas, sin tildes, «$1.410» / «USD 1410» → «1410 dolares», «40%» → «40 por ciento», «kilos» → «kg».
  acierta(p, texto): la respuesta normalizada de p aparece en el texto normalizado.
  variantes(p): [[respuesta]] (lo usa _chunks para ubicar la respuesta dentro del documento).
"""
import re
import unicodedata


def normalizar(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", t)                       # 1.410 → 1410
    t = re.sub(r"(?:\$|usd|us\$)\s?(\d+(?:,\d+)?)", r"\1 dolares", t)  # $20 → 20 dolares
    t = re.sub(r"(\d+(?:,\d+)?)\s?%", r"\1 por ciento", t)
    t = re.sub(r"\b(kilos|kilogramos)\b", "kg", t)
    return re.sub(r"\s+", " ", t)


def acierta(p, texto):
    return normalizar(p["respuesta"]) in normalizar(texto)


def variantes(p):
    return [[p["respuesta"]]]
