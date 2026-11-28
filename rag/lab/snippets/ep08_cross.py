import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _rerank import cargar_cross
from _corpus import DOCS, texto_doc

tok, modelo = cargar_cross()
doc = texto_doc(next(d for d in DOCS if d["titulo"].startswith("Modelo QX-699")))
# >>>
x = tok(["¿Cuánto pesa la QX-699?"], [doc], return_tensors="pt")
toks = tok.convert_ids_to_tokens(x["input_ids"][0])
i = toks.index("</s>")                        # fin de la pregunta
print(toks[i - 3:i + 5])                      # la costura pregunta | documento

with torch.no_grad():
    h = modelo.roberta(**x).last_hidden_state          # (1, T, 384)
    c = torch.tanh(modelo.classifier.dense(h[:, 0]))   # vector de <s>: (1, 384)
    s = modelo.classifier.out_proj(c)                  # w·c + b: un número
    igual = torch.allclose(s, modelo(**x).logits, atol=1e-5)
print(f"h {tuple(h.shape)} -> c {tuple(c.shape)} -> logit {s.item():.2f}")
print(f"igual a modelo(**x): {igual}   sigmoide {torch.sigmoid(s).item():.4f}")
print(f"capas: {modelo.config.num_hidden_layers}, d = {modelo.config.hidden_size}")
# <<<
