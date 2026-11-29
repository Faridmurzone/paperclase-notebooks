import json, os, re, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import _aritmetica as A
fila = json.load(open(os.path.join(AQUI, "..", "datos", "ep04_muestras.json")))["sistema"]["filas"][1]
muestras = [m["texto"] for m in fila["muestras"]]      # 8 respuestas reales de Qwen (T=1, top-p 0.9)
# >>>
def extraer(texto):                    # el entero dentro de UNA <answer>
    m = re.findall(r"<answer>(.*?)</answer>", texto, re.S)
    ok = len(m) == 1 and re.fullmatch(r"\s*-?\d+\s*", m[0])
    return int(m[0]) if ok else None

def formato(texto):                    # razona y termina en la etiqueta
    t = texto.strip()
    antes = t.split("<answer>")[0].strip()
    return float(len(antes) >= 20 and t.endswith("</answer>")
                 and t.count("</answer>") == 1 and extraer(t) is not None)

def reward(texto, correcta=159):       # acierto + medio punto de formato
    return float(extraer(texto) == correcta) + 0.5 * formato(texto)

for i in [3, 0, 2, 5]:
    t = muestras[i]
    final = t[-30:].replace("\n", " ")       # el final, en una línea
    print(f"r={reward(t):.1f}  …{final}")
# <<<
# misma lógica que lab/snippets/_aritmetica.py, sobre las 1000 respuestas guardadas (ep04 y ep01 "sistema")
todas = [(m["texto"], f["respuesta"]) for f in json.load(open(os.path.join(AQUI, "..", "datos", "ep04_muestras.json")))["sistema"]["filas"] for m in f["muestras"]]
todas += [(f["muestras"][0]["texto"], f["respuesta"]) for f in json.load(open(os.path.join(AQUI, "..", "datos", "ep01_greedy.json")))["sistema"]["filas"]]
for t, c in todas:
    assert reward(t, c) == A.recompensa(t, c), t
