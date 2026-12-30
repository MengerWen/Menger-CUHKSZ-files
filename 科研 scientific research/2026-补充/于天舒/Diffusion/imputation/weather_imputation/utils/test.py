import torch

from torch import Tensor

def is_centrosymmetry(x: Tensor) -> bool:
   return torch.isclose(x, torch.flip(x, [-2, -1])).all()

def is_skew_centrosymmetric(x: Tensor) -> bool:
   return torch.isclose(x, -torch.flip(x, [-2, -1])).all()

def is_hermitian(x: Tensor):
   return torch.isclose(
      x, torch.conj(x.transpose(-1, -2)),
      rtol=1e-3, atol=1e-3
    )


