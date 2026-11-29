"""ep08: un batch con prompts de distinto largo: left padding, attention mask, y la misma salida que de a uno."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar

model, tok = cargar("0.5B", torch.float32)
dev = next(model.parameters()).device
prompts = ["El faro se enciende", "Los sábados la biblioteca del puerto",
           "Para llegar al faro hay que caminar por un sendero"]
# >>>
tok.padding_side = "left"           # el relleno va a la izquierda
batch = tok(prompts, return_tensors="pt", padding=True).to(dev)
print("ids:", tuple(batch.input_ids.shape))
for fila in batch.attention_mask.tolist():
    print("  máscara:", "".join(str(x) for x in fila))
juntos = model.generate(**batch, max_new_tokens=8, do_sample=False)
juntos = juntos[:, batch.input_ids.shape[1]:]
for i, p in enumerate(prompts):
    solo = tok(p, return_tensors="pt").to(dev)
    uno = model.generate(**solo, max_new_tokens=8, do_sample=False)
    igual = uno[0, solo.input_ids.shape[1]:].tolist() == juntos[i].tolist()
    print(f"prompt {i}: igual que de a uno = {igual}")
# <<<
