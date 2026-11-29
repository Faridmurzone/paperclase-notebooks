import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _modelo  # noqa: F401  (modo offline)
from transformers import AutoConfig, AutoModelForCausalLM
import torch
# >>>
for nombre in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
    with torch.device("meta"):                       # solo formas, sin memoria
        m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(nombre))
    N = sum(p.numel() for p in m.parameters())       # atados: una vez
    print(f"{nombre.split('/')[1][:12]}: N = {N / 1e9:.2f} mil millones")
    print("   " + "  ".join(f"{formato} {N * b / 1e9:.2f} GB" for formato, b
                          in (("float32", 4), ("float16", 2), ("int4", 0.5))))
# <<<
