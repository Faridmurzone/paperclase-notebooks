import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import hippo_legs
torch.set_printoptions(precision=2)
# >>>
A, B = hippo_legs(4)               # N = 4, con el signo de S4
print("A =")
print(A)
print("B =", B)
print("autovalores de A:", torch.linalg.eigvals(A).real)
# <<<
