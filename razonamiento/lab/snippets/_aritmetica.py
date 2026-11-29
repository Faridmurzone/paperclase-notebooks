"""Problemas de aritmética sintéticos con respuesta verificable (serie «Razonamiento y GRPO»).

Lo importan los snippets de todos los episodios. No cambiar las firmas sin avisar.

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _aritmetica import generar_problemas, instruccion, extraer_respuesta, recompensa

Funciones:
    generar_problemas(n, semilla=0, nivel=2) -> list[dict(id, pregunta, respuesta:int, cuenta:str, nivel)]
        Determinista: la misma semilla da los mismos problemas. Enunciados en castellano, con objetos neutros
        (cajas, frascos, asientos…), nunca personas. nivel 1 = dos operaciones; 2 = tres; 3 = cuatro.
    instruccion(problema, modo="formato") -> str   el pedido que va como turno del usuario:
        "directo"  → «Respondé solo con el número.»
        "cot"      → «Pensá paso a paso y al final escribí la respuesta.»
        "formato"  → pide <think>…</think> y <answer>N</answer> (el formato que verifica el reward)
    extraer_respuesta(texto, estricto=True) -> int | None
        estricto=True: solo lo que está dentro de <answer>…</answer> (si hay uno solo y es un entero).
        estricto=False: si no hay etiqueta, el último número entero del texto (sirve para "directo" y "cot").
    reward_formato(texto, minimo=20) -> 0.0 | 1.0   1 si hay razonamiento y termina en UNA <answer>entero</answer>
        (medido 12/11, nivel 2: con instruccion(p, "formato") y sin system prompt, ~1 % greedy y ~3 % muestreando;
         con SISTEMA (ejemplo one-shot), ~33 % greedy y ~31 % muestreando. Ver SISTEMA más abajo.)
    SISTEMA: system prompt one-shot con el formato; prompt_chat(tok, p["pregunta"], sistema=SISTEMA).
    reward_respuesta(texto, correcta, estricto=True) -> 0.0 | 1.0
    recompensa(texto, correcta, peso_formato=0.5) -> float   reward_respuesta + peso_formato * reward_formato

Datos 100 % sintéticos.
"""
import random
import re

# Plantillas: (enunciado con {a} {b} {c} {d} {e}, función que da la respuesta, cuenta legible, nivel)
# Los valores se eligen para que todo dé entero y positivo.
_PLANTILLAS = [
    # nivel 1: dos operaciones
    ("En un depósito hay {a} cajas con {b} frascos cada una. Llegan {c} frascos sueltos. ¿Cuántos frascos hay en total?",
     lambda a, b, c, d, e: a * b + c, "{a}·{b} + {c}", 1),
    ("Un tren tiene {a} vagones con {b} asientos cada uno. Se ocupan {c} asientos. ¿Cuántos asientos quedan libres?",
     lambda a, b, c, d, e: a * b - c, "{a}·{b} − {c}", 1),
    ("Una huerta tiene {a} filas de {b} plantas. Se secan {c} plantas en cada fila. ¿Cuántas plantas quedan?",
     lambda a, b, c, d, e: a * (b - c), "{a}·({b} − {c})", 1),
    ("Hay {a} paquetes de {b} hojas y {c} hojas sueltas. ¿Cuántas hojas hay?",
     lambda a, b, c, d, e: a * b + c, "{a}·{b} + {c}", 1),
    # nivel 2: tres operaciones
    ("Se compran {a} paquetes de {b} lápices y {c} paquetes de {d} lápices. ¿Cuántos lápices se compraron?",
     lambda a, b, c, d, e: a * b + c * d, "{a}·{b} + {c}·{d}", 2),
    ("Un estante tiene {a} cajas de {b} tornillos. Se usan {c} tornillos y después llegan {d} cajas más de {b}. ¿Cuántos tornillos hay ahora?",
     lambda a, b, c, d, e: a * b - c + d * b, "{a}·{b} − {c} + {d}·{b}", 2),
    ("Un edificio tiene {a} pisos con {b} ventanas cada uno. Se limpian {c} ventanas por día durante {d} días. ¿Cuántas ventanas faltan limpiar?",
     lambda a, b, c, d, e: a * b - c * d, "{a}·{b} − {c}·{d}", 2),
    ("Una fábrica arma {a} sillas por hora durante {b} horas y después {c} sillas por hora durante {d} horas. ¿Cuántas sillas arma?",
     lambda a, b, c, d, e: a * b + c * d, "{a}·{b} + {c}·{d}", 2),
    # nivel 3: cuatro operaciones
    ("Un almacén recibe {a} cajas de {b} botellas y {c} cajas de {d} botellas. Se venden {e} botellas. ¿Cuántas botellas quedan?",
     lambda a, b, c, d, e: a * b + c * d - e, "{a}·{b} + {c}·{d} − {e}", 3),
    ("Un colectivo hace {a} viajes por día con {b} pasajeros por viaje, durante {c} días. Después hace {d} viajes más con {e} pasajeros. ¿Cuántos pasajeros llevó?",
     lambda a, b, c, d, e: a * b * c + d * e, "{a}·{b}·{c} + {d}·{e}", 3),
]


def _valores(rng, nivel):
    a = rng.randint(12, 48)
    b = rng.randint(3, 9)
    c = rng.randint(2, 9) if nivel == 1 else rng.randint(4, 29)
    d = rng.randint(3, 9)
    e = rng.randint(5, 60)
    return a, b, c, d, e


def generar_problemas(n, semilla=0, nivel=2):
    """n problemas deterministas. nivel: 1, 2 o 3 (solo plantillas de ese nivel)."""
    rng = random.Random(semilla * 1000 + nivel)
    plantillas = [p for p in _PLANTILLAS if p[3] == nivel]
    out = []
    while len(out) < n:
        texto, f, cuenta, niv = plantillas[rng.randrange(len(plantillas))]
        a, b, c, d, e = _valores(rng, nivel)
        if "Se secan" in texto:
            c = rng.randint(1, b - 1)
        r = f(a, b, c, d, e)
        if r <= 0:
            continue
        v = dict(a=a, b=b, c=c, d=d, e=e)
        out.append(dict(id=f"n{nivel}s{semilla}-{len(out):04d}", pregunta=texto.format(**v), respuesta=r,
                        cuenta=cuenta.format(**v), nivel=niv))
    return out


# System prompt con un ejemplo (one-shot) del formato que verifica reward_formato. Medido el 12/11 sobre 128 problemas de
# nivel 2 (semilla 5): greedy → formato 33 %, acierto estricto 22 %; muestreando (T=1, top-p 0.9, 4 por problema) →
# formato 31 %, acierto estricto 17 %. Sin este ejemplo, pidiendo las etiquetas en el turno del usuario, formato ≈ 1–3 %.
# Uso: prompt_chat(tok, problema["pregunta"], sistema=SISTEMA)
SISTEMA = ("Respondés problemas de aritmética. Razonás paso a paso, escribiendo cada cuenta. Al final escribís solo "
           "el número dentro de <answer> </answer>. Ejemplo:\nHay 3 cajas de 4: 3 * 4 = 12. Llegan 2 más: 12 + 2 = 14.\n"
           "<answer>14</answer>")

_PEDIDOS = {
    "directo": "Respondé solo con el número.",
    "cot": "Pensá paso a paso y al final escribí la respuesta.",
    "formato": ("Pensá paso a paso dentro de <think> </think> y después escribí solo el número final "
                "dentro de <answer> </answer>."),
}


def instruccion(problema, modo="formato"):
    """Texto del turno del usuario: el enunciado más el pedido según el modo ("directo", "cot" o "formato")."""
    preg = problema["pregunta"] if isinstance(problema, dict) else str(problema)
    return f"{preg} {_PEDIDOS[modo]}"


_NUM = re.compile(r"-?\d[\d.,]*\d|-?\d")
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)


def _entero(s):
    """'1.234' y '1,234' → 1234 (separador de miles); '166.0' → 166; '3.5' → 3.5 (no es entero: nunca acierta)."""
    s = s.strip().rstrip(".,")
    if re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", s):
        return int(s.replace(".", "").replace(",", ""))
    try:
        x = float(s.replace(",", "."))
    except ValueError:
        return None
    return int(x) if x.is_integer() else x


def extraer_respuesta(texto, estricto=True):
    """estricto: el entero dentro de la única etiqueta <answer>; si no hay exactamente una, None.
    no estricto: si no hay etiqueta válida, el último número del texto (o None si no hay ninguno)."""
    etiquetas = _ANSWER.findall(texto)
    if len(etiquetas) == 1:
        m = re.fullmatch(r"\s*(-?\d[\d.,]*)\s*", etiquetas[0])
        if m:
            return _entero(m.group(1))
    if estricto:
        return None
    nums = _NUM.findall(texto)
    return _entero(nums[-1]) if nums else None


def reward_formato(texto, minimo=20):
    """1.0 si el texto es: razonamiento (al menos `minimo` caracteres) y al final UNA etiqueta <answer>entero</answer>,
    sin nada después. Las etiquetas <think> </think> son opcionales: Qwen 0.5B casi nunca las escribe bien."""
    t = texto.strip()
    if t.count("<answer>") != 1 or t.count("</answer>") != 1 or not t.endswith("</answer>"):
        return 0.0
    antes, adentro = t[:-len("</answer>")].split("<answer>")
    razonamiento = antes.replace("<think>", "").replace("</think>", "").strip()
    return 1.0 if len(razonamiento) >= minimo and re.fullmatch(r"\s*-?\d+\s*", adentro) else 0.0


def reward_respuesta(texto, correcta, estricto=True):
    """1.0 si la respuesta extraída es igual a la correcta."""
    return 1.0 if extraer_respuesta(texto, estricto) == correcta else 0.0


def recompensa(texto, correcta, peso_formato=0.5):
    """Reward total de una completion: acierto (0 o 1) + peso_formato · formato (0 o 1)."""
    return reward_respuesta(texto, correcta) + peso_formato * reward_formato(texto)


# (marcadores vacíos para que correr_snippets.py sin prefijo no falle con este módulo)
# >>>
# <<<
