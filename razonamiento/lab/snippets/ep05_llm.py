import json, os, sys
import torch
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from _qwen import cargar, prompt_chat, logprobs_tokens
from _aritmetica import SISTEMA, generar_problemas, recompensa
torch.manual_seed(0)
tok, model = cargar()
problema = generar_problemas(200, semilla=7, nivel=2)[1]          # el de las sillas
fila = json.load(open(os.path.join(AQUI, "..", "datos", "ep04_muestras.json")))["sistema"]["filas"][1]
textos = [m["texto"] for m in fila["muestras"]]                   # 8 respuestas reales (ep04)
p_ids = [tok(prompt_chat(tok, problema["pregunta"], sistema=SISTEMA), return_tensors="pt", add_special_tokens=False).input_ids[0]] * 8
c_ids = [tok(t, return_tensors="pt", add_special_tokens=False).input_ids[0] for t in textos]
model.requires_grad_(True)
# >>>
r = torch.tensor([recompensa(t, 159) for t in textos])    # verificador
logp, mascara = logprobs_tokens(model, p_ids, c_ids, tok.pad_token_id)
log_pi = logp.sum(-1)                        # log π(y_i) = Σ_t log π(y_t)
loss = -(r.to(log_pi.device) * log_pi).mean()   # REINFORCE, igual que antes
loss.backward()
print("r     ", " ".join(f"{x:3.1f}" for x in r.tolist()))
print("log π ", " ".join(f"{x:3.0f}" for x in log_pi.tolist()))

opt = torch.optim.SGD(model.parameters(), lr=2e-6)
opt.step()                                   # un solo paso
with torch.no_grad():
    nuevo = logprobs_tokens(model, p_ids, c_ids, tok.pad_token_id)[0].sum(-1)
print("Δlog π", " ".join(f"{x:+.1f}" for x in (nuevo - log_pi).tolist()))
# <<<
