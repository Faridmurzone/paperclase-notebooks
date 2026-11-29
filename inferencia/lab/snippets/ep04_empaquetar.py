import torch
# >>>
q = torch.tensor([3, 12, 7, 0, 15, 9])             # enteros de 4 bits (0..15)

bajo, alto = q[0::2], q[1::2]                      # pares: (3,12) (7,0) (15,9)
p = (bajo | (alto << 4)).to(torch.uint8)           # dos por byte
print("bytes:", p.tolist(), [format(b, "08b") for b in p.tolist()])

vuelta = torch.stack([p & 0x0F, p >> 4], dim=-1).flatten()
print("vuelta:", vuelta.tolist(), " iguales:", torch.equal(vuelta, q.to(torch.uint8)))
print(f"{q.numel()} pesos en {p.numel()} bytes")
# <<<
