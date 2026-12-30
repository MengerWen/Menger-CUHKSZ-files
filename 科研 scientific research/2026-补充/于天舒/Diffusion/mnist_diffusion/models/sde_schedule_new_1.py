import torch
from torch import Tensor
from typing import Tuple

__all__ = ['SDESchedule']

class SDESchedule():
    def __init__(
            self,
            sigma_min: float = 0.1,  # 最小噪声标准差
            sigma_max: float = 20.0  # 最大噪声标准差
        ) -> None:
        assert sigma_min < sigma_max
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def log_mean_coeff(self, t: Tensor) -> Tensor:
        '''
        计算对数均值系数, 定义了数据在扩散过程中如何衰减。
        EDM框架中的关键公式, 控制数据随时间的衰减速率。
        '''
        return -0.25 * (t ** 2) * (self.sigma_max - self.sigma_min) - 0.5 * t * self.sigma_min
    
    def d_log_mean_coeff(self, t: Tensor) -> Tensor:
        '''
        对数均值系数的时间导数, 用于计算反向过程。
        '''
        return -0.5 * t * (self.sigma_max - self.sigma_min) - 0.5 * self.sigma_min

    def alpha(self, t: Tensor) -> Tensor:
        '''
        计算均值缩放系数α(t)。
        在前向过程中, 数据会乘以α(t)进行衰减: x_t = α(t) * x_0 + σ(t) * ε
        '''
        return torch.exp(self.log_mean_coeff(t))
    
    def d_alpha(self, t: Tensor) -> Tensor:
        return self.alpha(t) * self.d_log_mean_coeff(t)

    def sigma(self, t: Tensor) -> Tensor:
        '''
        计算噪声标准差σ(t)。
        这个设计确保α(t)² + σ(t)² = 1, 保持信号能量守恒。
        '''
        return torch.sqrt(1 - torch.exp(2 * self.log_mean_coeff(t)))
    
    def d_sigma(self, t: Tensor) -> Tensor:
        p_sigma_t = 2 * self.log_mean_coeff(t)
        sigma_t = torch.sqrt(1 - torch.exp(p_sigma_t))
        return torch.exp(p_sigma_t) * (2 * self.d_log_mean_coeff(t)) / (-2 * sigma_t)

    def sde_forward(
            self,
            x0: Tensor,  # 原始图像 [B, C, H, W]
            t: Tensor | None = None  # 可选的时间步
        ) -> Tuple[Tensor, Tensor, Tensor]:
        '''
        前向扩散过程
        
        实现了扩散过程的正向传递, 将数据逐渐转化为噪声。
        t=0对应无噪声数据, t=1对应纯噪声。
        
        前向扩散过程: 
            1. 对批次中的每个样本随机采样时间步t ∈ [0,1]
            2. 计算该时间步对应的α(t)和σ(t)
            3. 使用公式生成加噪图像: xₜ = α(t)·x₀ + σ(t)·ε
            4. 返回时间步t、加噪图像xₜ和噪声ε
        '''
        device = x0.device
        
        # 随机采样时间步t (每个样本一个时间步)
        if t is None:
            t = torch.rand(x0.size(0), device=device)
        
        # 计算alpha_t和sigma_t
        alpha_t = self.alpha(t)
        sigma_t = self.sigma(t)
        
        # 调整维度以支持广播 [B, 1, 1, 1] for [B, C, H, W]
        view_shape = (-1,) + (1,) * (x0.dim() - 1)
        alpha_t = alpha_t.view(view_shape)
        sigma_t = sigma_t.view(view_shape)
        
        # 采样噪声并计算加噪数据
        noise = torch.randn_like(x0)  # 标准高斯噪声
        xt = alpha_t * x0 + sigma_t * noise  # 加噪公式
        
        return t, xt, noise