"""ep06: MHA, GQA y MQA son la misma cuenta con distinta cantidad de heads de K y V."""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, h_q, d_h = 6, 4, 8          # 6 tokens, 4 heads de query, d_h = 8
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)

# >>>
def atencion_grupos(q, k, v):            # q: (h_q,T,d_h)  k, v: (h_kv,T,d_h)
    h_kv = k.shape[0]
    g = h_q // h_kv                      # queries por grupo
    qg = q.reshape(h_kv, g, T, d_h)      # agrupar las queries, sin copiar K
    s = qg @ k.transpose(-1, -2)[:, None] / d_h ** 0.5   # (h_kv, g, T, T)
    a = s.masked_fill(causal, float("-inf")).softmax(-1)
    return (a @ v[:, None]).reshape(h_q, T, d_h)

q = torch.randn(h_q, T, d_h)
for h_kv, nombre in [(4, "MHA"), (2, "GQA"), (1, "MQA")]:
    k, v = torch.randn(h_kv, T, d_h), torch.randn(h_kv, T, d_h)
    g = h_q // h_kv                      # referencia: copiar K y V g veces
    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(g, 0),
                                         v.repeat_interleave(g, 0), is_causal=True)
    dif = (atencion_grupos(q, k, v) - ref).abs().max()
    print(f"{nombre}: K guardada {tuple(k.shape)}, g = {g}, dif = {dif:.1e}")
# <<<
