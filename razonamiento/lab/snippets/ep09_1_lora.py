import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grpo import modelo
tok, base = modelo()
# >>>
from peft import LoraConfig, get_peft_model

config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(base, config)
n = sum(p.numel() for p in model.parameters() if p.requires_grad)
N = sum(p.numel() for p in model.parameters())
print(f"entrenables {n:,} de {N:,}")
print(f"es el {100 * n / N:.2f} %")

capa = model.base_model.model.model.layers[0].self_attn.q_proj
print("W:", tuple(capa.base_layer.weight.shape))
print("A:", tuple(capa.lora_A["default"].weight.shape),
      " B:", tuple(capa.lora_B["default"].weight.shape))
print("B arranca en cero:", bool((capa.lora_B["default"].weight == 0).all()))
# <<<
