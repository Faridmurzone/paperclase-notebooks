import math
import os
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)
torch.set_num_threads(2)
STDLIB = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13"
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
codigo = open(os.path.join(STDLIB, "textwrap.py")).read()     # código neutro
# >>>
ids = torch.tensor([tok(codigo).input_ids[:2048]])   # 2048 tokens

def perplexity(modelo, ventana=512):
    nll, n = 0.0, 0
    for i in range(0, ids.shape[1], ventana):          # de a 512 tokens
        x = ids[:, i:i + ventana]
        logits = modelo(x).logits[0, :-1]
        nll += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n += x.shape[1] - 1
    return math.exp(nll / n)                           # e^(pérdida media)

for nombre in ["state-spaces/mamba-130m-hf", "EleutherAI/pythia-160m"]:
    modelo = AutoModelForCausalLM.from_pretrained(nombre)
    print(f"{nombre.split('/')[1]:15s} perplexity {perplexity(modelo):.2f}")
# <<<
