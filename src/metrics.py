"""
评估指标模块

提供用于评估重建质量的各种指标。
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional
from skimage.metrics import structural_similarity as ssim
from .complex import to_complex, amp_phase
from .forward import forward_intensity_patch


def rmse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """
    计算均方根误差
    
    Args:
        pred: 预测值
        target: 目标值
        mask: 可选的掩码
        
    Returns:
        RMSE值
    """
    diff = pred - target
    if mask is not None:
        diff = diff * mask
        count = mask.sum()
    else:
        count = diff.numel()
    
    mse = torch.sum(diff ** 2) / count
    return torch.sqrt(mse).item()


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: Optional[float] = None) -> float:
    """
    计算峰值信噪比
    
    Args:
        pred: 预测值
        target: 目标值  
        max_val: 最大值，如果None则自动计算
        
    Returns:
        PSNR值（dB）
    """
    if max_val is None:
        max_val = target.max().item()
    
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float('inf')
    
    psnr_val = 20 * torch.log10(torch.tensor(max_val)) - 10 * torch.log10(mse)
    return psnr_val.item()


def ssim_metric(pred: torch.Tensor, target: torch.Tensor, 
               data_range: Optional[float] = None) -> float:
    """
    计算结构相似性指数
    
    Args:
        pred: 预测值 (H, W)
        target: 目标值 (H, W)
        data_range: 数据范围
        
    Returns:
        SSIM值
    """
    if pred.dim() > 2:
        pred = pred.squeeze()
    if target.dim() > 2:
        target = target.squeeze()
    
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    if data_range is None:
        data_range = target_np.max() - target_np.min()
    
    return ssim(target_np, pred_np, data_range=data_range)


def phase_rmse(pred_2ch: torch.Tensor, target_2ch: torch.Tensor, 
              mask: Optional[torch.Tensor] = None) -> float:
    """
    计算相位RMSE（处理相位缠绕）
    
    Args:
        pred_2ch: 预测复数 (2, H, W) 或 (B, 2, H, W)
        target_2ch: 目标复数 (2, H, W) 或 (B, 2, H, W)
        mask: 可选掩码
        
    Returns:
        相位RMSE值
    """
    # 确保是批量格式
    if pred_2ch.dim() == 3:
        pred_2ch = pred_2ch.unsqueeze(0)
    if target_2ch.dim() == 3:
        target_2ch = target_2ch.unsqueeze(0)
    
    # 计算相位
    _, pred_phase = amp_phase(pred_2ch)
    _, target_phase = amp_phase(target_2ch)
    
    # 处理相位缠绕：计算最小相位差
    phase_diff = pred_phase - target_phase
    phase_diff = torch.remainder(phase_diff + torch.pi, 2 * torch.pi) - torch.pi
    
    # 计算RMSE
    if mask is not None:
        phase_diff = phase_diff * mask
        count = mask.sum()
    else:
        count = phase_diff.numel()
    
    rmse_val = torch.sqrt(torch.sum(phase_diff ** 2) / count)
    return rmse_val.item()


def amplitude_rmse(pred_2ch: torch.Tensor, target_2ch: torch.Tensor,
                  mask: Optional[torch.Tensor] = None) -> float:
    """
    计算幅度RMSE
    
    Args:
        pred_2ch: 预测复数 (2, H, W) 或 (B, 2, H, W)
        target_2ch: 目标复数 (2, H, W) 或 (B, 2, H, W)
        mask: 可选掩码
        
    Returns:
        幅度RMSE值
    """
    if pred_2ch.dim() == 3:
        pred_2ch = pred_2ch.unsqueeze(0)
    if target_2ch.dim() == 3:
        target_2ch = target_2ch.unsqueeze(0)
    
    pred_amp, _ = amp_phase(pred_2ch)
    target_amp, _ = amp_phase(target_2ch)
    
    return rmse(pred_amp, target_amp, mask)


def measurement_residual(O_pred: torch.Tensor, P_patch: torch.Tensor, 
                        I_obs: torch.Tensor, fft_pad: int = 0) -> float:
    """
    计算测量残差
    
    Args:
        O_pred: 预测样品复场 (B, 2, H, W)
        P_patch: 探针复场 (B, 2, H, W)
        I_obs: 观测强度 (B, 1, H, W)
        fft_pad: FFT零填充
        
    Returns:
        相对残差
    """
    I_pred = forward_intensity_patch(O_pred, P_patch, fft_pad)
    
    residual = torch.norm(I_pred - I_obs).item()
    norm = torch.norm(I_obs).item()
    
    return residual / (norm + 1e-8)


def fourier_ring_correlation(pred: torch.Tensor, target: torch.Tensor,
                            num_rings: int = 50) -> Dict[str, np.ndarray]:
    """
    计算傅里叶环相关（FRC）
    
    Args:
        pred: 预测图像 (H, W)
        target: 目标图像 (H, W)
        num_rings: 环的数量
        
    Returns:
        包含频率和FRC的字典
    """
    if pred.dim() > 2:
        pred = pred.squeeze()
    if target.dim() > 2:
        target = target.squeeze()
    
    H, W = pred.shape
    center_y, center_x = H // 2, W // 2
    
    # 计算频率坐标
    y, x = torch.meshgrid(torch.arange(H) - center_y, torch.arange(W) - center_x, indexing='ij')
    r = torch.sqrt(x**2 + y**2)
    
    # 傅里叶变换
    F_pred = torch.fft.fft2(pred)
    F_target = torch.fft.fft2(target)
    F_pred = torch.fft.fftshift(F_pred)
    F_target = torch.fft.fftshift(F_target)
    
    # 计算FRC
    max_r = min(center_y, center_x)
    freqs = torch.linspace(0, max_r, num_rings)
    frc_values = []
    
    for i in range(len(freqs) - 1):
        r_min, r_max = freqs[i], freqs[i + 1]
        mask = (r >= r_min) & (r < r_max)
        
        if mask.sum() == 0:
            frc_values.append(0.0)
            continue
        
        # 计算相关系数
        f1 = F_pred[mask]
        f2 = F_target[mask]
        
        numerator = torch.abs(torch.sum(f1 * torch.conj(f2)))
        denominator = torch.sqrt(torch.sum(torch.abs(f1)**2) * torch.sum(torch.abs(f2)**2))
        
        if denominator > 0:
            frc = numerator / denominator
        else:
            frc = 0.0
        
        frc_values.append(frc.item())
    
    # 归一化频率
    norm_freqs = (freqs[:-1] + freqs[1:]) / 2 / max_r
    
    return {
        'frequency': norm_freqs.numpy(),
        'frc': np.array(frc_values)
    }


def compute_patch_metrics(pred_2ch: torch.Tensor, target_2ch: torch.Tensor,
                         P_patch: Optional[torch.Tensor] = None,
                         I_obs: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """
    计算patch重建的综合指标
    
    Args:
        pred_2ch: 预测复场 (B, 2, H, W)
        target_2ch: 目标复场 (B, 2, H, W)
        P_patch: 探针复场（用于计算测量残差）
        I_obs: 观测强度（用于计算测量残差）
        
    Returns:
        指标字典
    """
    metrics = {}
    
    # 幅度和相位分离
    pred_amp, pred_phase = amp_phase(pred_2ch)
    target_amp, target_phase = amp_phase(target_2ch)
    
    # 基本指标
    metrics['rmse'] = rmse(pred_2ch, target_2ch)
    metrics['amp_rmse'] = amplitude_rmse(pred_2ch, target_2ch)
    metrics['phase_rmse'] = phase_rmse(pred_2ch, target_2ch)
    
    # PSNR（基于幅度）
    metrics['psnr'] = psnr(pred_amp, target_amp)
    
    # SSIM（基于幅度）
    if pred_amp.dim() > 2:
        amp_pred_2d = pred_amp[0] if pred_amp.size(0) == 1 else pred_amp.mean(0)
        amp_target_2d = target_amp[0] if target_amp.size(0) == 1 else target_amp.mean(0)
    else:
        amp_pred_2d = pred_amp
        amp_target_2d = target_amp
    
    metrics['ssim'] = ssim_metric(amp_pred_2d, amp_target_2d)
    
    # 测量残差（如果提供了探针和观测数据）
    if P_patch is not None and I_obs is not None:
        metrics['measurement_residual'] = measurement_residual(pred_2ch, P_patch, I_obs)
    
    # 复数相关性
    pred_complex = to_complex(pred_2ch).flatten()
    target_complex = to_complex(target_2ch).flatten()
    
    correlation = torch.abs(torch.sum(pred_complex * torch.conj(target_complex)))
    correlation /= torch.sqrt(torch.sum(torch.abs(pred_complex)**2) * torch.sum(torch.abs(target_complex)**2))
    metrics['complex_correlation'] = correlation.item()
    
    # 能量保存
    pred_energy = torch.sum(torch.abs(pred_complex)**2).item()
    target_energy = torch.sum(torch.abs(target_complex)**2).item()
    metrics['energy_ratio'] = pred_energy / (target_energy + 1e-8)
    
    return metrics


def compute_stitching_metrics(O_full_pred: torch.Tensor, O_full_target: torch.Tensor,
                             save_frc: bool = False) -> Dict[str, float]:
    """
    计算完整重建的指标
    
    Args:
        O_full_pred: 预测的完整复场 (2, H, W)
        O_full_target: 目标完整复场 (2, H, W)
        save_frc: 是否保存FRC曲线
        
    Returns:
        指标字典
    """
    # 基本指标
    metrics = compute_patch_metrics(
        O_full_pred.unsqueeze(0), 
        O_full_target.unsqueeze(0)
    )
    
    # FRC分析
    if save_frc:
        pred_amp, _ = amp_phase(O_full_pred.unsqueeze(0))
        target_amp, _ = amp_phase(O_full_target.unsqueeze(0))
        
        frc_result = fourier_ring_correlation(pred_amp.squeeze(), target_amp.squeeze())
        
        # 找到FRC=0.5的频率（分辨率阈值）
        frc_values = frc_result['frc']
        freqs = frc_result['frequency']
        
        resolution_idx = np.where(frc_values < 0.5)[0]
        if len(resolution_idx) > 0:
            resolution_freq = freqs[resolution_idx[0]]
        else:
            resolution_freq = freqs[-1]
        
        metrics['resolution_freq'] = resolution_freq
        metrics['frc_data'] = frc_result
    
    return metrics


class MetricsLogger:
    """
    指标记录器，用于跟踪训练/验证过程中的指标
    """
    
    def __init__(self):
        self.metrics_history = {}
        self.current_metrics = {}
    
    def update(self, metrics: Dict[str, float], step: int):
        """更新指标"""
        self.current_metrics = metrics.copy()
        
        for key, value in metrics.items():
            if key not in self.metrics_history:
                self.metrics_history[key] = []
            self.metrics_history[key].append((step, value))
    
    def get_best(self, metric_name: str, mode: str = 'min') -> tuple:
        """
        获取最佳指标
        
        Args:
            metric_name: 指标名称
            mode: 'min' 或 'max'
            
        Returns:
            (best_value, best_step)
        """
        if metric_name not in self.metrics_history:
            return None, None
        
        values = self.metrics_history[metric_name]
        if mode == 'min':
            best_idx = np.argmin([v[1] for v in values])
        else:
            best_idx = np.argmax([v[1] for v in values])
        
        return values[best_idx]
    
    def get_recent_avg(self, metric_name: str, window: int = 10) -> float:
        """获取最近几步的平均值"""
        if metric_name not in self.metrics_history:
            return 0.0
        
        values = [v[1] for v in self.metrics_history[metric_name][-window:]]
        return np.mean(values)
    
    def save_history(self, file_path: str):
        """保存指标历史"""
        import json
        
        # 转换为可序列化格式
        serializable_history = {}
        for key, values in self.metrics_history.items():
            serializable_history[key] = {
                'steps': [v[0] for v in values],
                'values': [v[1] for v in values]
            }
        
        with open(file_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)