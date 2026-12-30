import torch
from torch import Tensor

from typing import Tuple

__all__ = ['SDESchedule']

class SDESchedule():
    def __init__(
            self,
            sigma_min: float = 0.1,
            sigma_max: float = 20.0
        ) -> None:
        assert sigma_min < sigma_max
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def log_mean_coeff(self, t: Tensor) -> Tensor:
        return -0.25 * (t ** 2) * (self.sigma_max - self.sigma_min) - 0.5 * t * self.sigma_min
    
    def d_log_mean_coeff(self, t: Tensor) -> Tensor:
        return -0.5 * t * (self.sigma_max - self.sigma_min) - 0.5 * self.sigma_min

    def alpha(self, t: Tensor) -> Tensor:
        return torch.exp(self.log_mean_coeff(t))
    
    def d_alpha(self, t: Tensor) -> Tensor:
        return self.alpha(t) * self.d_log_mean_coeff(t)

    def sigma(self, t: Tensor) -> Tensor:
        return torch.sqrt(1 - torch.exp(2 * self.log_mean_coeff(t)))
    
    def d_sigma(self, t: Tensor) -> Tensor:
        p_sigma_t = 2 * self.log_mean_coeff(t)
        sigma_t = torch.sqrt(1 - torch.exp(p_sigma_t))
        return torch.exp(p_sigma_t) * (2 * self.d_log_mean_coeff(t)) / (-2 * sigma_t)

    def sde_forward(
            self,
            x0: Tensor,
            t: Tensor | None = None
        ) -> Tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError()
