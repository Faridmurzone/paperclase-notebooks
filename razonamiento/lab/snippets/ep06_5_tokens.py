import torch
torch.manual_seed(1)
vocab, T = 6, 5
# >>>
logits = torch.zeros(T, vocab, requires_grad=True)   # «modelo»: 5 posiciones
resp = torch.tensor([[1, 4, 2, 2, 5],                 # respuesta 1
                     [3, 0, 2, 1, 5]])                # respuesta 2
R = torch.tensor([2., 0.])                            # sus recompensas
A = R - R.mean()                                      # ventaja: [+1, −1]

logp = logits.log_softmax(-1)[torch.arange(T), resp]  # 2 × 5 log-probs
loss = -(A[:, None] * logp).mean()                    # la misma A en cada token
loss.backward()
with torch.no_grad():
    nuevo = (logits - 1.0 * logits.grad).log_softmax(-1)[torch.arange(T), resp]
print("ventaja:", A.numpy())
print("Δ log π, resp 1:", (nuevo - logp)[0].detach().numpy().round(2))
print("Δ log π, resp 2:", (nuevo - logp)[1].detach().numpy().round(2))
# <<<
