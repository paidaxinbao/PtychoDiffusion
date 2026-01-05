"""
窗函数模块

提供用于拼接的各种窗函数，包括Tukey窗和Hann窗。
"""

import torch
import math


def tukey_1d(length: int, alpha: float = 0.5, device: str = 'cpu') -> torch.Tensor:
    """
    生成1D Tukey窗
    
    Args:
        length: 窗长度
        alpha: 锥形参数，0为矩形窗，1为Hann窗
        device: 设备
        
    Returns:
        1D Tukey窗 (length,)
    """
    n = torch.arange(length, device=device, dtype=torch.float32)
    w = torch.ones(length, device=device, dtype=torch.float32)
    
    # 左侧锥形部分
    cond1 = n < alpha * (length - 1) / 2
    w[cond1] = 0.5 * (1 + torch.cos(math.pi * (2 * n[cond1] / (alpha * (length - 1)) - 1)))
    
    # 右侧锥形部分
    cond2 = n > (length - 1) * (1 - alpha / 2)
    w[cond2] = 0.5 * (1 + torch.cos(math.pi * (2 * n[cond2] / (alpha * (length - 1)) - 2 / alpha + 1)))
    
    return w


def tukey_2d(height: int, width: int, alpha: float = 0.5, device: str = 'cpu') -> torch.Tensor:
    """
    生成2D Tukey窗
    
    Args:
        height: 窗高度
        width: 窗宽度  
        alpha: 锥形参数
        device: 设备
        
    Returns:
        2D Tukey窗 (height, width)
    """
    wx = tukey_1d(width, alpha, device)
    wy = tukey_1d(height, alpha, device)
    W = torch.outer(wy, wx)
    return W


def hann_1d(length: int, device: str = 'cpu') -> torch.Tensor:
    """
    生成1D Hann窗
    
    Args:
        length: 窗长度
        device: 设备
        
    Returns:
        1D Hann窗 (length,)
    """
    n = torch.arange(length, device=device, dtype=torch.float32)
    w = 0.5 * (1 - torch.cos(2 * math.pi * n / (length - 1)))
    return w


def hann_2d(height: int, width: int, device: str = 'cpu') -> torch.Tensor:
    """
    生成2D Hann窗
    
    Args:
        height: 窗高度
        width: 窗宽度
        device: 设备
        
    Returns:
        2D Hann窗 (height, width)
    """
    wx = hann_1d(width, device)
    wy = hann_1d(height, device)
    W = torch.outer(wy, wx)
    return W


def gaussian_2d(height: int, width: int, sigma: float = 1.0, device: str = 'cpu') -> torch.Tensor:
    """
    生成2D高斯窗
    
    Args:
        height: 窗高度
        width: 窗宽度
        sigma: 高斯标准差（相对于窗尺寸）
        device: 设备
        
    Returns:
        2D高斯窗 (height, width)
    """
    y = torch.arange(height, device=device, dtype=torch.float32) - (height - 1) / 2
    x = torch.arange(width, device=device, dtype=torch.float32) - (width - 1) / 2
    
    # 归一化坐标
    y_norm = y / (height / 2)
    x_norm = x / (width / 2)
    
    Y, X = torch.meshgrid(y_norm, x_norm, indexing='ij')
    W = torch.exp(-(X**2 + Y**2) / (2 * sigma**2))
    
    return W


def get_window_2d(height: int, width: int, window_type: str = 'tukey', 
                  alpha: float = 0.5, device: str = 'cpu') -> torch.Tensor:
    """
    获取指定类型的2D窗函数
    
    Args:
        height: 窗高度
        width: 窗宽度
        window_type: 窗类型 ('tukey', 'hann', 'gaussian')
        alpha: 窗参数（tukey的锥形参数或gaussian的sigma）
        device: 设备
        
    Returns:
        2D窗函数 (height, width)
    """
    if window_type.lower() == 'tukey':
        return tukey_2d(height, width, alpha, device)
    elif window_type.lower() == 'hann':
        return hann_2d(height, width, device)
    elif window_type.lower() == 'gaussian':
        return gaussian_2d(height, width, alpha, device)
    else:
        raise ValueError(f"Unsupported window type: {window_type}")


def apply_window_padding(window: torch.Tensor, pad_size: int) -> torch.Tensor:
    """
    对窗函数应用边缘填充，避免边界伪影
    
    Args:
        window: 输入窗函数 (H, W)
        pad_size: 填充大小
        
    Returns:
        填充后的窗函数
    """
    if pad_size <= 0:
        return window
        
    # 使用边缘值填充
    padded = torch.nn.functional.pad(window, (pad_size, pad_size, pad_size, pad_size), 
                                   mode='replicate')
    return padded


def normalize_window(window: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    归一化窗函数，确保最大值为1且防止除零
    
    Args:
        window: 输入窗函数
        eps: 防止除零的小常数
        
    Returns:
        归一化的窗函数
    """
    max_val = torch.max(window)
    return window / (max_val + eps)