import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _modelo  # noqa: F401  (modo offline, sin barras de progreso)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
# >>>
nombre = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(nombre)
model = AutoModelForCausalLM.from_pretrained(nombre, dtype=torch.float16)
model = model.to("mps").eval()          # la GPU de la Mac

mensajes = [{"role": "user",
             "content": "Explicá en tres frases cómo funciona un faro."}]
texto = tok.apply_chat_template(mensajes, tokenize=False,
                                add_generation_prompt=True)
ids = tok(texto, return_tensors="pt").input_ids.to("mps")

print("forma de ids:", tuple(ids.shape))
print("últimos:", " ".join(tok.convert_ids_to_tokens(ids[0, -3:])))
print("vocabulario:", model.config.vocab_size)
print("parámetros:", sum(p.numel() for p in model.parameters()))
# <<<
