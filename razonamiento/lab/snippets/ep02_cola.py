import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat, generar_ids
tok, model = cargar()
q = "¿Cuánto es 37 * 4 + 18? Pensá paso a paso y al final escribí la respuesta."
prompt = prompt_chat(tok, q)
p_ids, c_ids = generar_ids([prompt])                      # la respuesta greedy, 99 tokens
ids = torch.cat([p_ids[0], c_ids[0]])[None].to(model.device)
with torch.no_grad():
    logits = model(ids).logits[0, len(p_ids[0]) - 1:-1].float().cpu()   # una fila por token generado
# >>>
probs = torch.softmax(logits, dim=-1)          # [99 posiciones, 151 936]
raros = probs < 1e-3                           # tokens con menos de 1 en mil
cola = (probs * raros).sum(-1)                 # masa de la cola, por posición
print(f"posiciones: {len(cola)}")
print(f"masa de la cola, promedio: {cola.mean():.4f}   máxima: {cola.max():.3f}")
p_ninguno = torch.prod(1 - cola)               # nunca caer en la cola
print(f"P(al menos un token raro en {len(cola)}): {1 - p_ninguno:.2f}")
p_200 = (1 - cola.mean()) ** 200
print(f"…y en 200 tokens: {1 - p_200:.2f}")
# <<<
