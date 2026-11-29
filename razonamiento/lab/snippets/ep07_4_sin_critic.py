import os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.utils import logging; logging.set_verbosity_error()
# >>>
cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
with torch.device("meta"):                  # arma la red sin reservar memoria
    m = AutoModelForCausalLM.from_config(cfg)
P = sum(p.numel() for p in m.parameters()) / 1e9
gb = lambda n: n * P * 4                    # float32: 4 bytes por peso
# entrenado: pesos + gradiente + 2 estados de Adam = 4 copias
ppo = {"política": 4, "critic": 4, "referencia": 1, "reward model": 1}
grpo = {"política": 4, "referencia": 1}     # el reward es un verificador
print(f"parámetros del modelo: {P:.3f} mil millones")
print(f"PPO:  {sum(ppo.values())} copias = {gb(sum(ppo.values())):.1f} GB")
print(f"GRPO: {sum(grpo.values())} copias = {gb(sum(grpo.values())):.1f} GB")
# <<<
