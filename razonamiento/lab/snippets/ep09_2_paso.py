import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from peft import LoraConfig, get_peft_model
from _grpo import modelo, prompt, logp_tokens
from _qwen import generar_ids
from _aritmetica import generar_problemas, recompensa
tok, base = modelo()                                # Qwen 0.5B en CPU, para que corra en segundos
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                       target_modules=["q_proj", "v_proj"]))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
p = generar_problemas(6, semilla=42, nivel=1)[0]
G, T, eps, beta = 4, 0.7, 0.2, 0.04
p_ids, c_ids = generar_ids([prompt(tok, p)], n=G, temperatura=T, max_nuevos=96,
                           semilla=3, model=model, tok=tok)        # 4 respuestas, como en ep07
textos = tok.batch_decode(c_ids, skip_special_tokens=True)
# >>>
r = torch.tensor([recompensa(t, p["respuesta"]) for t in textos])
A = ((r - r.mean()) / (r.std() + 1e-4))[:, None]          # ventaja del grupo
with torch.no_grad():
    lp_old, m = logp_tokens(model, p_ids, c_ids, T, tok.pad_token_id)
    with model.disable_adapter():                          # reference model
        lp_ref, _ = logp_tokens(model, p_ids, c_ids, T, tok.pad_token_id)
lp, m = logp_tokens(model, p_ids, c_ids, T, tok.pad_token_id)
ratio = (lp - lp_old).exp()
sup = torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A)
kl = (lp_ref - lp).exp() - (lp_ref - lp) - 1
loss = -(((sup - beta * kl) * m).sum(1) / m.sum(1)).mean()
loss.backward()
norma = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
print("r:", r.tolist())
print("A:", [round(a, 2) for a in A.flatten().tolist()])
print(f"ratio {ratio[m > 0].mean():.3f}   KL {kl[m > 0].mean():.3f}")
print(f"pérdida {loss.item():+.3f}   |grad| {norma:.2f}")
# <<<
