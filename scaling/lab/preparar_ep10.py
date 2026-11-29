"""ep10: mide Qwen2.5-0.5B-Instruct y Qwen2.5-1.5B-Instruct sobre el MISMO texto de validación que los modelos chicos.

    qwen   → lab/datos/ep10_qwen.json
        bpb_128: bits por byte sobre las mismas 256 ventanas de 129 bytes que usa _escala.evaluar (semilla 1234):
                 contexto corto, comparable con los modelos chicos (que tienen n_ctx = 128).
        bpb_largo: bits por byte sobre 24 pedazos de ~2048 bytes (cortados en fin de línea): contexto largo.
        linea: «completar la línea» sobre los 300 ejemplos de _escala_b.ejemplos_linea(): con teacher forcing,
               exact match = el argmax acierta TODOS los tokens de la línea (equivale a que greedy la reproduzca
               con esa tokenización); también acierto por token y bits por byte de la línea.
    chicos → lab/datos/ep10_chicos.json: lo mismo (por bytes) para los 7 modelos del barrido principal (E.BARRIDO).

Se usa el texto crudo, sin chat template. Uso: cd lab && .venv/bin/python -I preparar_ep10.py [qwen|chicos]"""
import math
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import _escala as E  # noqa: E402
import _escala_b as B  # noqa: E402

LN2 = math.log(2)


def ventanas_128():
    _, va = E.cargar_splits()
    g = np.random.default_rng(1234)                      # las mismas ventanas que E.evaluar
    ini = g.integers(0, len(va) - E.N_CTX - 1, 256)
    return [va[i:i + E.N_CTX + 1].tobytes() for i in ini]


def pedazos_largos(n=24, largo=2048):
    _, va = E.cargar_splits()
    b = va.tobytes()
    sal, pos = [], 0
    paso = len(b) // n
    for k in range(n):
        ini = b.find(b"\n", k * paso) + 1
        fin = b.find(b"\n", ini + largo) + 1
        sal.append(b[ini:fin])
    return sal


def nll_qwen(modelo, tok, ids):
    """Suma de −log p (nats) de ids[1:] dado lo anterior."""
    x = torch.tensor([ids], device=modelo.device)
    with torch.no_grad():
        lg = modelo(x).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum").item(), lg


def medir_qwen(nombre, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(nombre)
    modelo = AutoModelForCausalLM.from_pretrained(nombre, torch_dtype=torch.float32).to(dev).eval()
    n_total = sum(p.numel() for p in modelo.parameters())
    n_emb = modelo.get_input_embeddings().weight.numel()

    def bpb(textos):
        nats, bytes_ = 0.0, 0
        for t in textos:
            s = t.decode("utf-8", "replace")
            ids = tok(s, add_special_tokens=False)["input_ids"]
            primero = len(tok.decode(ids[:1]).encode("utf-8"))
            n, _ = nll_qwen(modelo, tok, ids)
            nats += n
            bytes_ += len(s.encode("utf-8")) - primero      # bytes predichos: todo menos el primer token
        return nats / (LN2 * bytes_)

    t0 = time.time()
    b128 = bpb(ventanas_128())
    blargo = bpb(pedazos_largos())
    em, acc_tok, nats_l, bytes_l, ejemplos = 0, [], 0.0, 0, []
    _, va = E.cargar_splits()
    vb = va.tobytes()
    for ctx, linea in B.ejemplos_linea():
        # tokenización canónica del texto real (contexto + línea + lo que sigue): los tokens objetivo son todos los
        # que tocan algún byte de la línea (Qwen pega el '\n' a la indentación, así que no se corta a mano)
        pos = vb.find(ctx + linea)
        texto = vb[pos:pos + len(ctx) + len(linea) + 16].decode("utf-8", "ignore")
        enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        s0, s1 = len(ctx), len(ctx) + len(linea)
        objetivo = [k for k, (u, v) in enumerate(offs) if u < s1 and v > s0]
        k0, k1 = objetivo[0], objetivo[-1] + 1
        x = torch.tensor([ids[:k1]], device=dev)
        with torch.no_grad():
            lg = modelo(x).logits[0].float()
        b = ids[k0:k1]
        pred = lg[k0 - 1:k1 - 1].argmax(-1).tolist()
        ok = [int(p == q) for p, q in zip(pred, b)]
        em += int(all(ok))
        acc_tok.append(float(np.mean(ok)))
        nats_l += torch.nn.functional.cross_entropy(lg[k0 - 1:k1 - 1], torch.tensor(b, device=dev),
                                                    reduction="sum").item()
        bytes_l += offs[k1 - 1][1] - offs[k0][0]
        if len(ejemplos) < 40:
            ejemplos.append(dict(linea=linea.decode(), pred=tok.decode(pred), ok=all(ok)))
    n_ej = len(acc_tok)
    res = dict(modelo=nombre, N_total=n_total, N_sin_emb=n_total - n_emb, bpb_128=b128, bpb_largo=blargo,
               em=em / n_ej, acierto_token=float(np.mean(acc_tok)), bpb_linea=nats_l / (LN2 * bytes_l),
               n_ejemplos=n_ej, segundos=round(time.time() - t0, 1), ejemplos=ejemplos)
    print(f"{nombre}: N={n_total:,} bpb_128={b128:.3f} bpb_largo={blargo:.3f} EM={em / n_ej:.3f} "
          f"acc_tok={np.mean(acc_tok):.3f} bpb_linea={res['bpb_linea']:.3f} ({res['segundos']}s)", flush=True)
    del modelo
    return res


def medir_chico(m, dev):
    """Modelo chico de bytes: bpb en las ventanas de E.evaluar y «completar la línea» por bytes."""
    _, va = E.cargar_splits()
    loss = E.evaluar(m, va, 256, dev=dev)
    ej = B.ejemplos_linea()
    em, acc, nats, nb, ejemplos, errores = 0, [], 0.0, 0, [], []
    with torch.no_grad():
        for ctx, linea in ej:
            ids = list(ctx + linea)
            x = torch.tensor([ids[:-1]], device=dev)
            lg = m(x)[0, len(ctx) - 1:]
            y = torch.tensor(list(linea), device=dev)
            pred = lg.argmax(-1)
            ok = (pred == y).float()
            em += int(ok.min().item() == 1.0)
            acc.append(ok.mean().item())
            errores.append(len(linea) - ok.sum().item())
            nats += torch.nn.functional.cross_entropy(lg, y, reduction="sum").item()
            nb += len(linea)
            if len(ejemplos) < 40:
                ejemplos.append(dict(linea=linea.decode(), pred=bytes(pred.tolist()).decode("ascii", "replace"),
                                     ok=bool(ok.min().item() == 1.0)))
    return dict(N=E.contar_N(m), N_total=E.contar_total(m), bpb_128=loss / LN2, em=em / len(ej),
                acierto_byte=float(np.mean(acc)), errores_por_linea=float(np.mean(errores)),
                largo_medio=float(np.mean([len(l) for _, l in ej])), bpb_linea=nats / (LN2 * nb), ejemplos=ejemplos)


def main(que):
    dev = E.dispositivo()
    if "qwen" in que:
        res = [medir_qwen(n, dev) for n in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")]
        B.guardar("ep10_qwen.json", res)
    if "chicos" in que:
        res = []
        for cfg in E.BARRIDO:                               # los 7 tamaños del barrido principal (con pesos)
            m = E.cargar_modelo(cfg, dev)
            if m is None:
                print(f"falta {cfg}", flush=True)
                continue
            r = medir_chico(m, dev)
            r["cfg"] = cfg
            print(f"N={r['N']:>9,} bpb={r['bpb_128']:.3f} EM={r['em']:.3f} acc_byte={r['acierto_byte']:.3f}", flush=True)
            res.append(r)
        B.guardar("ep10_chicos.json", sorted(res, key=lambda r: r["N"]))


main(sys.argv[1:] or ["qwen"])
