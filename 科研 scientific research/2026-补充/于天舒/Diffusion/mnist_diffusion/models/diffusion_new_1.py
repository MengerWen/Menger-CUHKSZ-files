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

        # 初始化SDE调度
        self.sde_scheule = SDEScheule(
            diffusion_config.sigma_min,
            diffusion_config.sigma_max,
        )
        
        self.device = model_config.device
        self.t_eps = diffusion_config.t_eps
        self.matching = diffusion_config.matching

        from models.KarasUnet.nets import KarrasUnet
        # 初始化KarrasUnet网络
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
        '''
        扩展src以匹配out的批次大小, 保持其他维度为1以便广播
        '''
        while src.dim() < out.dim():
            src = src.unsqueeze(-1)
        return src.expand_as(out)
    
    def get_loss(self, batch: Iterable[Tensor]) -> Tuple[Dict[str, Tensor], int]:
        '''
        训练损失函数: 
        分数匹配的核心思想——网络学习预测添加到数据中的噪声, 等价于学习数据分布的梯度(score)。
        
        训练过程: 
            1. 输入批次数据(原始图像x₀和标签y)
            2. 使用sde_forward对图像加噪, 得到xₜ和噪声ε
            3. 网络以(xₜ, y, t)为输入, 预测噪声ε_θ
            4. 计算预测噪声ε_θ和真实噪声ε的均方误差
            5. 通过最小化该损失, 网络学习逆转扩散过程
        '''
        x0, y = batch # x0: 原始图像, y: 标签
        
        # 前向扩散: 加噪
        t, xt, noise = self.sde_scheule.sde_forward(x0)

        loss_dict = {}
        
        # 网络预测噪声
        eps_model: Tensor = self.network(xt, y, t)
        assert eps_model.shape == noise.shape

        # 计算MSE损失
        loss = (eps_model - noise).square()
        loss_dict['score'] = loss.mean()
        loss_dict['total'] = loss_dict['score']

        return loss_dict, loss.size(0)

    @torch.no_grad()
    def ode_reverse(self, s: Tensor, t: Tensor, xt: Tensor, y: Tensor) -> Tensor:
        '''
        反向采样(生成)过程:
        实现了ODE方程反向过程, 是随机微分方程(SDE)的确定形式, 提供更稳定的采样。
        
        反向步骤: 
            1. 输入当前时间t、下一步时间s、当前状态xₜ和标签y
            2. 计算当前σₜ和下一步σₛ
            3. 网络预测当前噪声ε_θ
            4. 使用EDM采样公式更新状态: xₛ = xₜ - (σₜ² - σₛ²)·(ε_θ/σₜ)
        '''
        # 计算当前时间t和下一步时间s的sigma值
        sigma_t = self.sde_scheule.sigma(t)
        sigma_s = self.sde_scheule.sigma(s)
        
        # 扩展时间步以匹配批次大小
        t_batch = t.expand(xt.size(0))
        
        # 预测噪声
        eps_model = self.network(xt, y, t_batch)
        
        # EDM采样公式: x_{s} = x_t - (σ_t² - σ_s²) * (ε_θ / σ_t)
        x_s = xt - (sigma_t**2 - sigma_s**2) * (eps_model / sigma_t)
        return x_s

    @torch.inference_mode()
    def sampling(self, data_shape: Tuple, label: Tensor, method: str | None = None) -> Tensor:
        '''
        完整采样流程
        
        生成过程: 
            1. 初始化随机噪声x_T ~ N(0,I)
            2. 设置200个时间步(从噪声最大到最小)
            3. 从t=1.0开始, 逐步迭代到t=ε
            4. 每一步使用ode_reverse更新图像状态
            5. 最终输出生成图像x₀
        '''
        itertor = self.ode_reverse  # 使用ODE反向迭代器
        
        # 创建200个时间步(从t_eps到1.0)
        timestamps = torch.linspace(self.t_eps, 1.0, 200)
        timestamps = timestamps.__reversed__().to(self.device)  # 反转: 从大到小
        
        # 从纯噪声开始
        xt = torch.randn(size=data_shape, device=self.device)
        pbar = tqdm(zip(timestamps[:-1], timestamps[1:]), leave=False, total=len(timestamps)-1, dynamic_ncols=True)
        
        # 迭代去噪
        for s, t in pbar:  # (s: 下一步, t: 当前步)
            xt = itertor(s, t, xt, label)
            
        return xt  # 生成图像