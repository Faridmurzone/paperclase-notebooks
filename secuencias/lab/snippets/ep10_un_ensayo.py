import math
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)
torch.set_num_threads(2)
STDLIB = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13"
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
relleno = tok(open(os.path.join(STDLIB, "textwrap.py")).read()).input_ids[1000:1064]   # 64 tokens de código
REPOS = ["state-spaces/mamba-130m-hf", "EleutherAI/pythia-160m"]
# >>>
a = tok("CLAVE_SECRETA = 4821\n\n").input_ids
q = tok("\n\nassert CLAVE_SECRETA ==").input_ids
r = tok(" 4821").input_ids                    # la respuesta, en tokens
x = torch.tensor([a + relleno + q + r])
pos = range(x.shape[1] - len(r) - 1, x.shape[1] - 1)

for repo in REPOS:
    modelo = AutoModelForCausalLM.from_pretrained(repo)
    logp = modelo(x).logits[0].log_softmax(-1)
    lp = sum(logp[p, t].item() for p, t in zip(pos, r))
    elige = [tok.decode(logp[p].argmax()) for p in pos]
    nombre = repo.split("/")[1].split("-")[0]
    print(f"{nombre:7s} {elige} p={math.exp(lp):.3f}")
print("correcto", [tok.decode(t) for t in r])
# <<<
