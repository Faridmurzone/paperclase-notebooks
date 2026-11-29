import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
assert tok("def f(x): return x").input_ids == \
    AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")("def f(x): return x").input_ids
x = tok("def suma(a, b):\n    return a + b\n" * 10, return_tensors="pt").input_ids
# >>>
mamba = AutoModelForCausalLM.from_pretrained("state-spaces/mamba-130m-hf")
pythia = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m")
print("tokens de entrada:", x.shape[1])

kv = pythia(x, use_cache=True).past_key_values        # una capa de 12
print("Pythia keys  :", tuple(kv.layers[0].keys.shape))
print("Pythia values:", tuple(kv.layers[0].values.shape))
est = mamba(x, use_cache=True).cache_params           # una capa de 24
capa = est.layers[0]
print("Mamba conv   :", tuple(capa.conv_states[0].shape))
print("Mamba ssm    :", tuple(capa.recurrent_states[0].shape))
# <<<
