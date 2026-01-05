"""
复数表示与转换工具模块

提供复数与两通道表示之间的转换，以及幅度/相位计算功能。
"""

import torch
import torch.nn.functional as F


def to_complex(two_ch: torch.Tensor) -> torch.Tensor:
    """
    将两通道表示转换为复数
    
    Args:
        two_ch: (B,2,H,W) 其中第二维为 [Real, Imag]
        
    Returns:
        复数张量 (B,H,W) complex
    """
    return torch.view_as_complex(two_ch.permute(0,2,3,1).contiguous())


def to_2ch(z: torch.Tensor) -> torch.Tensor:
    """
    将复数转换为两通道表示
    
    Args:
        z: (B,H,W) complex
        
    Returns:
        两通道张量 (B,2,H,W) 其中第二维为 [Real, Imag]
    """
    return torch.view_as_real(z).permute(0,3,1,2).contiguous()


def amp_phase(two_ch: torch.Tensor):
    """
    计算两通道复数的幅度和相位
    
    Args:
        two_ch: (B,2,H,W) 或 (...,2,H,W)
        
    Returns:
        amp: 幅度 (...,H,W)
        phase: 相位 (...,H,W)，范围 [-π, π]
    """
    z = to_complex(two_ch)
    amp = torch.abs(z)
    phase = torch.angle(z)
    return amp, phase


def complex_normalize(two_ch: torch.Tensor, eps: float = 1e-8):
    """
    对复数进行归一化（保持相位，归一化幅度）
    
    Args:
        two_ch: (B,2,H,W)
        eps: 防止除零的小常数
        
    Returns:
        归一化后的两通道表示 (B,2,H,W)
    """
    z = to_complex(two_ch)
    amp = torch.abs(z)
    phase = torch.angle(z)
    norm_amp = amp / (torch.sqrt(torch.mean(amp**2, dim=(-2,-1), keepdim=True)) + eps)
    norm_z = norm_amp * torch.exp(1j * phase)
    return to_2ch(norm_z)


def apply_phase_shift(two_ch: torch.Tensor, shift: torch.Tensor):
    """
    应用全局相位偏移
    
    Args:
        two_ch: (B,2,H,W)
        shift: (B,) 或标量，相位偏移量
        
    Returns:
        相位偏移后的两通道表示 (B,2,H,W)
    """
    z = to_complex(two_ch)
    if shift.dim() == 0:  # 标量
        shift = shift.expand(z.size(0))
    shift = shift.view(-1, 1, 1)  # (B,1,1)
    shifted_z = z * torch.exp(1j * shift)
    return to_2ch(shifted_z)


def complex_rms(two_ch: torch.Tensor, dim=None):
    """
    计算复数的RMS值
    
    Args:
        two_ch: (...,2,H,W)
        dim: 计算维度，默认为最后两维
        
    Returns:
        RMS值
    """
    z = to_complex(two_ch)
    if dim is None:
        dim = (-2, -1)
    return torch.sqrt(torch.mean(torch.abs(z)**2, dim=dim))


def phase_unwrap_2d(phase: torch.Tensor):
    """
    2D相位展开（简单版本）
    
    Args:
        phase: (...,H,W) 相位图
        
    Returns:
        展开后的相位图
    """
    # 简单的基于梯度的相位展开
    # 更复杂的实现可以使用专门的相位展开算法
    diff_h = torch.diff(phase, dim=-2, prepend=phase[..., :1, :])
    diff_w = torch.diff(phase, dim=-1, prepend=phase[..., :, :1])
    
    # 包装到 [-π, π]
    diff_h = torch.remainder(diff_h + torch.pi, 2*torch.pi) - torch.pi
    diff_w = torch.remainder(diff_w + torch.pi, 2*torch.pi) - torch.pi
    
    # 累积积分
    unwrapped = torch.cumsum(diff_h, dim=-2)
    unwrapped = torch.cumsum(diff_w, dim=-1)
    
    return unwrapped