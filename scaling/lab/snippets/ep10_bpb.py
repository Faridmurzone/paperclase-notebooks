import math
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

import _escala as E

logging.set_verbosity_error()
logging.disable_progress_bar()
torch.manual_seed(0)
_, val = E.cargar_splits()
g = np.random.default_rng(1234)              # las mismas ventanas que evalúan los modelos chicos
ventanas = [val[i:i + 129].tobytes() for i in g.integers(0, len(val) - 129, 32)]

# >>>
nombre = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(nombre)
qwen = AutoModelForCausalLM.from_pretrained(nombre, dtype=torch.float32)
nats, n_bytes, n_tokens = 0.0, 0, 0
for v in ventanas:                          # 32 pedazos de 129 bytes
    texto = v.decode("utf-8", "replace")
    ids = torch.tensor([tok(texto)["input_ids"]])
    with torch.no_grad():
        logits = qwen(ids).logits[0, :-1]
    nats += torch.nn.functional.cross_entropy(
        logits, ids[0, 1:], reduction="sum").item()
    n_bytes += len(texto.encode()) - len(tok.decode(ids[0, :1]).encode())
    n_tokens += ids.shape[1] - 1
print(f"bytes por token: {n_bytes / n_tokens:.2f}")
print(f"nats por token:  {nats / n_tokens:.3f}")
print(f"bits por byte:   {nats / (math.log(2) * n_bytes):.3f}")
# <<<
