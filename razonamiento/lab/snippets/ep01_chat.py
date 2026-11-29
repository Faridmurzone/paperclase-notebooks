import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _qwen import cargar, prompt_chat
# >>>
tok, model = cargar()                 # Qwen2.5 0.5B Instruct, offline
n = sum(p.numel() for p in model.parameters())
cfg = model.config
print(f"parámetros: {n / 1e6:.0f} millones")
print("capas:", cfg.num_hidden_layers)
print("vocabulario:", cfg.vocab_size, "tokens")

pregunta = "¿Cuánto es 37 * 4 + 18? Respondé solo con el número."
texto = prompt_chat(tok, pregunta)    # chat template de Qwen
ids = tok(texto).input_ids
print("tokens del prompt:", len(ids))
print("termina en:", " ".join(tok.convert_ids_to_tokens(ids[-3:])))
print("18 = 166 →", " ".join(tok.tokenize("18 = 166")))
# <<<
