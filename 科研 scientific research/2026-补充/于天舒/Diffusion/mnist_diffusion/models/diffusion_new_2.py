import numpy as np

import torch
import torch.nn as nn

from torch import Tensor

from tqdm import tqdm
from typing import Tuple, Dict, Iterable

from models.sde_schedule import SDEScheule

class Diffusion(nn.Module):
    def __init__(
        self,
        diffusion_config,
        model_config,
    ):
        super().__init__()
        self.diffusion_config = diffusion_config
        self.model_config = model_config

        self.sde_scheule = SDEScheule(
            diffusion_config.sigma_min,
            diffusion_config.sigma_max,
            diffusion_config.t_eps,
        )
        
        self.device = model_config.device

        self.t_eps = diffusion_config.t_eps

        self.matching = diffusion_config.matching

        from models.KarasUnet.nets import KarrasUnet
        self.network = KarrasUnet(
            image_size=28,
            dim=128,
            dim_max=512,
            num_downsamples=2,
            fourier_dim=8,
            attn_dim_head=16,
            num_classes=10,
            channels=1
        )

        self.network = self.network.to(self.device)
        print(f"{self.network._get_name()} #Params: {sum(p.numel() for p in self.network.parameters())}")

    def batch_extend_like(self, src: Tensor, out: Tensor) -> Tensor:
        # Extend src to match the shape of out by broadcasting or repeating
        src_expanded = src.expand_as(out)
        return src_expanded
    
    def get_loss(self, batch: Iterable[Tensor]) -> Tuple[Dict[str, Tensor], int]:
        x0, y = batch

        t, xt, noise = self.sde_scheule.sde_forward(x0)

        loss_dict = {}
        eps_model: Tensor = self.network(xt, y, t)
        assert eps_model.shape == noise.shape

        loss = (eps_model - noise).square()
        loss_dict['score'] = loss.mean()
        loss_dict['total'] = loss_dict['score']

        return loss_dict, loss.size(0)

    @torch.no_grad()
    def ode_reverse(self, s: Tensor, t: Tensor, xt: Tensor, y: Tensor) -> Tensor:
        B = xt.size(0)
        s = s * torch.ones(B, device=xt.device)
        t = t * torch.ones(B, device=xt.device)
        dt = t - s  # [B,]
        f_s = self.sde_scheule.d_log_mean_coeff(s)  # [B,]
        sigma_s = self.sde_scheule.sigma(s)  # [B,]
        d_sigma_s = self.sde_scheule.d_sigma(s)  # [B,]
        g_s_squared = 2 * sigma_s * d_sigma_s - 2 * f_s * sigma_s**2  # [B,]
        eps_theta = self.network(xt, y, s)  # [B, C, H, W]
        drift = f_s[:, None, None, None] * xt + 0.5 * g_s_squared[:, None, None, None] * (eps_theta / sigma_s[:, None, None, None])
        xt_next = xt + drift * dt[:, None, None, None]
        return xt_next
    

    @torch.inference_mode()
    def sampling(self, data_shape: Tuple, label: Tensor, method: str | None = None) -> Tensor:

        itertor = self.ode_reverse

        timestamps = torch.linspace(self.t_eps, 1.0, 200)

        timestamps = timestamps.flip(0).to(self.device)  # Corrected from __reversed__()
        # timestamps = timestamps.to(self.device)

        xt = torch.randn(size=data_shape, device=self.device)

        pbar = tqdm(zip(timestamps[:-1], timestamps[1:]), leave=False, total=len(timestamps)-1, dynamic_ncols=True)
        for s, t in pbar:
            xt = itertor(s, t, xt, label)
            
        return xt