"""
物理正演模型和数据一致性模块

实现单patch的ptychography正演模型，以及Poisson和sqrt-MSE损失函数。
包含与ptypy对齐的PtychoPropagator类，支持完整的远场传播物理模型。
"""

from math import sqrt
from typing import Optional, Tuple, Union, Dict
import numpy as np
import torch
import torch.fft as fft
import torch.nn.functional as F
from .complex import to_complex, to_2ch


# ============================================================================
# PtychoPropagator: 与ptypy对齐的远场传播器
# ============================================================================

class PtychoPropagator:
    """
    PyTorch实现的远场传播器，与ptypy的BasicFarfieldPropagator对齐。
    
    支持两种模式：
    - 'full': 完整物理模型，包含二次相位因子（需要energy, distance, psize参数）
    - 'simple': 仅使用归一化FFT（当参数不完整时的后备模式）
    
    参考: ptypy/core/geometry.py - BasicFarfieldPropagator
    
    Attributes:
        mode: 'full' 或 'simple'
        shape: (H, W) 帧尺寸
        sc: 前向FFT缩放因子
        isc: 逆向FFT缩放因子
        pre_fft: 前向FFT前的相位因子
        post_fft: 前向FFT后的相位因子
        pre_ifft: 逆向FFT前的相位因子
        post_ifft: 逆向FFT后的相位因子
    """
    
    # 能量到波长转换常数: λ(m) = _keV2m / E(keV)
    _keV2m = 1.23984193e-09
    
    def __init__(self,
                 shape: Tuple[int, int],
                 energy: Optional[float] = None,
                 distance: Optional[float] = None,
                 psize: Optional[Union[float, Tuple[float, float]]] = None,
                 resolution: Optional[Union[float, Tuple[float, float]]] = None,
                 center: str = 'fftshift',
                 dtype: torch.dtype = torch.complex64,
                 device: Union[str, torch.device] = 'cpu'):
        """
        初始化传播器。
        
        Args:
            shape: (H, W) 帧尺寸
            energy: 能量 (keV)，用于计算波长
            distance: 传播距离 (m)
            psize: 探测器像素尺寸 (m)，可为标量或 (px, py)
            resolution: 样品平面像素尺寸 (m)，可为标量或 (rx, ry)，
                如果未提供则从其他参数计算
            center: 中心约定，'fftshift' (默认，原点在shape//2) 或 'fft' (原点在[0,0])
            dtype: 复数数据类型
            device: 计算设备
        """
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.center = center
        
        # 存储物理参数
        self.energy = energy
        self.distance = distance
        self.psize = self._normalize_optional_spacing(psize)
        self.resolution = self._normalize_optional_spacing(resolution)
        
        # 确定模式
        if energy is not None and distance is not None and self.psize is not None:
            self.mode = 'full'
            self._init_full_mode()
        else:
            self.mode = 'simple'
            self._init_simple_mode()
    
    def _init_simple_mode(self):
        """初始化简单FFT模式（仅归一化）"""
        H, W = self.shape
        # 正交归一化缩放因子
        self.sc = 1.0 / np.sqrt(H * W)
        self.isc = np.sqrt(H * W)
        
        # 简单模式下没有相位因子
        self.pre_fft = None
        self.post_fft = None
        self.pre_ifft = None
        self.post_ifft = None
        self.pre_curve = None
        self.post_curve = None
    
    def _init_full_mode(self):
        """初始化完整物理模式（与ptypy对齐）"""
        H, W = self.shape
        
        # 计算波长
        lam = self._keV2m / self.energy
        lz = lam * self.distance
        
        psize_pair = np.array(self.psize, dtype=np.float64)

        # 计算样品平面像素尺寸（如果未提供）
        if self.resolution is not None:
            resolution_pair = np.array(self.resolution, dtype=np.float64)
        else:
            # 根据远场关系计算: resolution = lz / (shape * psize)
            resolution_pair = lz / (np.array([H, W], dtype=np.float64) * psize_pair)
            self.resolution = (float(resolution_pair[0]), float(resolution_pair[1]))
        resolution = self.resolution
        
        # 缩放因子（与ptypy一致）
        self.sc = 1.0 / np.sqrt(H * W)
        self.isc = np.sqrt(H * W)
        
        # 创建坐标网格
        # 样品平面坐标
        X, Y = self._grids(self.shape, resolution, self.center)
        # 探测器平面坐标
        V, W_coord = self._grids(self.shape, self.psize, self.center)
        
        # 转换为torch张量
        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        Y = torch.tensor(Y, dtype=torch.float32, device=self.device)
        V = torch.tensor(V, dtype=torch.float32, device=self.device)
        W_coord = torch.tensor(W_coord, dtype=torch.float32, device=self.device)
        
        # 计算相位因子（与ptypy的BasicFarfieldPropagator对齐）
        pi = np.pi
        
        # 二次相位因子（样品平面）
        self.pre_curve = torch.exp(
            1j * pi * (X**2 + Y**2) / lz
        ).to(self.dtype)
        
        # FFT前的完整相位因子：二次相位 + 位移因子
        self.pre_fft = self.pre_curve * torch.exp(
            -2.0 * pi * 1j * ((X - X[0, 0]) * V[0, 0] + (Y - Y[0, 0]) * W_coord[0, 0]) / lz
        ).to(self.dtype)
        
        # 二次相位因子（探测器平面）
        self.post_curve = torch.exp(
            1j * pi * (V**2 + W_coord**2) / lz
        ).to(self.dtype)
        
        # FFT后的完整相位因子
        self.post_fft = self.post_curve * torch.exp(
            -2.0 * pi * 1j * (X[0, 0] * V + Y[0, 0] * W_coord) / lz
        ).to(self.dtype)
        
        # 逆变换的相位因子
        self.pre_ifft = self.post_fft.conj()
        self.post_ifft = self.pre_fft.conj()
    
    @staticmethod
    def _ensure_pair(value: Union[float, Tuple[float, float], np.ndarray]) -> Tuple[float, float]:
        """
        将标量或长度为2的序列转换为 (x, y) 间距
        """
        if value is None:
            raise ValueError("Spacing value cannot be None")
        arr = np.array(value, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("Spacing value is empty")
        if arr.size == 1:
            return float(arr[0]), float(arr[0])
        if arr.size == 2:
            return float(arr[0]), float(arr[1])
        raise ValueError(f"Spacing value must have 1 or 2 elements, got {arr.size}")

    @classmethod
    def _normalize_optional_spacing(cls, value: Optional[Union[float, Tuple[float, float]]]) -> Optional[Tuple[float, float]]:
        if value is None:
            return None
        return cls._ensure_pair(value)

    def _grids(self, shape: Tuple[int, int], psize: Union[float, Tuple[float, float]], center: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建坐标网格（与ptypy的u.grids对齐）
        
        Args:
            shape: (H, W)
            psize: 像素尺寸（标量或(px, py)）
            center: 中心约定
            
        Returns:
            (X, Y) 坐标网格
        """
        H, W = shape
        
        # 确定中心位置
        if center == 'fftshift':
            cen = np.array([H // 2, W // 2])
        elif center == 'geometric':
            cen = np.array([H / 2.0 - 0.5, W / 2.0 - 0.5])
        elif center == 'fft':
            cen = np.array([0.0, 0.0])
        else:
            cen = np.array(center)
        
        # 创建索引网格
        i = np.arange(H) - cen[0]
        j = np.arange(W) - cen[1]
        
        # 创建2D网格并缩放
        Y, X = np.meshgrid(j, i)  # 注意：meshgrid的顺序
        sx, sy = self._ensure_pair(psize)
        X = X.astype(np.float64) * sx
        Y = Y.astype(np.float64) * sy
        
        return X, Y
    
    def fw(self, psi: torch.Tensor) -> torch.Tensor:
        """
        前向传播（样品平面 -> 探测器平面）
        
        Args:
            psi: 出射波 (..., H, W) complex
            
        Returns:
            远场复振幅 (..., H, W) complex
        """
        if self.mode == 'simple':
            # 简单模式：仅归一化FFT + fftshift
            return fft.fftshift(
                fft.fft2(psi, norm='ortho'),
                dim=(-2, -1)
            )
        else:
            # 完整模式：应用相位因子
            # 确保相位因子在正确的设备上
            pre = self.pre_fft.to(psi.device)
            post = self.post_fft.to(psi.device)
            
            # 前向传播: post_fft * sc * FFT(pre_fft * psi)
            psi_pre = pre * psi
            psi_fft = fft.fft2(psi_pre)
            return post * self.sc * psi_fft
    
    def bw(self, C: torch.Tensor) -> torch.Tensor:
        """
        后向传播（探测器平面 -> 样品平面）
        
        Args:
            C: 远场复振幅 (..., H, W) complex
            
        Returns:
            出射波 (..., H, W) complex
        """
        if self.mode == 'simple':
            # 简单模式：仅归一化IFFT + ifftshift
            return fft.ifft2(
                fft.ifftshift(C, dim=(-2, -1)),
                norm='ortho'
            )
        else:
            # 完整模式：应用共轭相位因子
            pre = self.pre_ifft.to(C.device)
            post = self.post_ifft.to(C.device)
            
            # 后向传播: IFFT(pre_ifft * C) * isc * post_ifft
            C_pre = pre * C
            C_ifft = fft.ifft2(C_pre)
            return C_ifft * self.isc * post
    
    def to(self, device: Union[str, torch.device]) -> 'PtychoPropagator':
        """
        移动传播器到指定设备
        
        Args:
            device: 目标设备
            
        Returns:
            self（支持链式调用）
        """
        self.device = torch.device(device)
        if self.pre_fft is not None:
            self.pre_fft = self.pre_fft.to(device)
        if self.post_fft is not None:
            self.post_fft = self.post_fft.to(device)
        if self.pre_ifft is not None:
            self.pre_ifft = self.pre_ifft.to(device)
        if self.post_ifft is not None:
            self.post_ifft = self.post_ifft.to(device)
        if self.pre_curve is not None:
            self.pre_curve = self.pre_curve.to(device)
        if self.post_curve is not None:
            self.post_curve = self.post_curve.to(device)
        return self
    
    def __repr__(self) -> str:
        return (f"PtychoPropagator(mode='{self.mode}', shape={self.shape}, "
                f"energy={self.energy}, distance={self.distance}, psize={self.psize})")


def create_propagator_from_params(shape: Tuple[int, int],
                                   energy: Optional[float] = None,
                                   distance: Optional[float] = None,
                                   psize: Optional[Union[float, Tuple[float, float]]] = None,
                                   resolution: Optional[Union[float, Tuple[float, float]]] = None,
                                   device: str = 'cpu') -> PtychoPropagator:
    """
    从参数创建传播器的便捷函数
    
    Args:
        shape: (H, W) 帧尺寸
        energy: 能量 (keV)
        distance: 传播距离 (m)
        psize: 探测器像素尺寸 (m)，可为标量或 (px, py)
        resolution: 样品平面像素尺寸 (m)，可为标量或 (rx, ry)
        device: 计算设备
        
    Returns:
        PtychoPropagator实例
    """
    return PtychoPropagator(
        shape=shape,
        energy=energy,
        distance=distance,
        psize=psize,
        resolution=resolution,
        device=device
    )


# ============================================================================
# 正演模型函数
# ============================================================================

def forward_intensity_patch(O_patch: torch.Tensor, P_patch: torch.Tensor, 
                          fft_pad: int = 0,
                          propagator: Optional[PtychoPropagator] = None) -> torch.Tensor:
    """
    单patch正演：计算衍射强度
    
    Args:
        O_patch: 样品复场 (B,2,H,W)
        P_patch: 探针复场 (B,2,H,W)  
        fft_pad: FFT零填充大小
        propagator: 可选的传播器，如果提供则使用完整物理模型
        
    Returns:
        衍射强度 (B,1,Hf,Wf)
    """
    # 转换为复数
    zO = to_complex(O_patch)  # (B,H,W) complex
    zP = to_complex(P_patch)  # (B,H,W) complex
    
    # 出射波 = 样品 × 探针
    psi = zO * zP  # (B,H,W) complex
    
    # 可选的零填充
    if fft_pad > 0:
        pad_i = int(fft_pad)
        pad = (pad_i, pad_i, pad_i, pad_i)
        psi = F.pad(psi.real, pad) + 1j * F.pad(psi.imag, pad)
    
    # 前向传播
    if propagator is not None:
        # 使用传播器（完整物理模型或简单模式）
        C = propagator.fw(psi)
    else:
        # 后备：使用简单FFT（与原代码兼容）
        C = fft.fftshift(fft.fft2(psi, norm='ortho'), dim=(-2,-1))
    
    # 计算强度
    I = torch.abs(C) ** 2  # (B,Hf,Wf)
    
    return I.unsqueeze(1)  # (B,1,Hf,Wf)


def local_backproj_sqrtI(I_patch: torch.Tensor, P_patch: torch.Tensor, 
                        eps: float = 1e-8,
                        propagator: Optional[PtychoPropagator] = None) -> torch.Tensor:
    """
    基于sqrt强度的快速反投影，生成O_init
    
    Args:
        I_patch: 观测强度 (B,1,H,W)
        P_patch: 探针复场 (B,2,H,W)
        eps: 防止除零的小常数
        propagator: 可选的传播器
        
    Returns:
        初始样品复场估计 (B,2,H,W)
    """
    # 获取强度的平方根作为幅度
    amp = torch.sqrt(torch.clamp(I_patch, min=0.0) + eps)  # (B,1,H,W)
    amp = amp.squeeze(1)  # (B,H,W)
    
    # 零相位假设，构造复场
    C0 = torch.complex(amp, torch.zeros_like(amp))  # (B,H,W) complex
    
    # 反FFT得到出射波
    if propagator is not None:
        psi0 = propagator.bw(C0)
    else:
        # 后备：使用简单IFFT（与原代码兼容）
        psi0 = fft.ifft2(fft.ifftshift(C0, dim=(-2,-1)), norm='ortho')
    
    # 探针去卷积：O = psi / P
    P = to_complex(P_patch)  # (B,H,W) complex
    P_conj = torch.conj(P)
    P_abs2 = torch.abs(P) ** 2
    
    # 稳定化除法
    O_init = psi0 * P_conj / (P_abs2 + eps)
    
    return to_2ch(O_init)  # (B,2,H,W)


# ============================================================================
# 损失函数
# ============================================================================

def poisson_nll(I_pred: torch.Tensor, I_obs: torch.Tensor, 
               eps: float = 1e-8, reduction: str = 'sum') -> torch.Tensor:
    """
    Poisson负对数似然损失
    
    Args:
        I_pred: 预测强度 (B,1,H,W)
        I_obs: 观测强度 (B,1,H,W)
        eps: 防止log(0)的小常数
        reduction: 'sum', 'mean' 或 'none'
        
    Returns:
        Poisson NLL损失
    """
    # 兼容字符串/张量 eps
    if not isinstance(eps, (float, int)):
        if torch.is_tensor(eps) and eps.numel() == 1:
            eps = float(eps.item())
        else:
            eps = 1e-8
    I_pred_safe = torch.clamp(I_pred, min=float(eps))
    loss = I_pred_safe - I_obs * torch.log(I_pred_safe)
    
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def sqrt_mse(I_pred: torch.Tensor, I_obs: torch.Tensor, 
            eps: float = 1e-8, reduction: str = 'sum') -> torch.Tensor:
    """
    平方根MSE损失（稳定的Poisson替代）
    
    Args:
        I_pred: 预测强度 (B,1,H,W)
        I_obs: 观测强度 (B,1,H,W)
        eps: 防止sqrt(0)的小常数
        reduction: 'sum', 'mean' 或 'none'
        
    Returns:
        sqrt-MSE损失
    """
    # 兼容字符串/张量 eps
    if not isinstance(eps, (float, int)):
        if torch.is_tensor(eps) and eps.numel() == 1:
            eps = float(eps.item())
        else:
            eps = 1e-8
    eps_t = torch.tensor(float(eps), dtype=I_pred.dtype, device=I_pred.device)
    y_pred = torch.sqrt(torch.clamp(I_pred, min=0.0) + eps_t)
    y_obs = torch.sqrt(torch.clamp(I_obs, min=0.0) + eps_t)
    loss = (y_pred - y_obs) ** 2
    
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def norm2(I_pred: torch.Tensor, I_obs: torch.Tensor) -> torch.Tensor:
    """
    计算2范数
    """
    return torch.norm(torch.abs(I_pred - I_obs), p=2)


# ============================================================================
# 频域约束函数（与ptypy对齐）
# ============================================================================

def apply_modulus_constraint(exit_wave_fft: torch.Tensor, 
                             I_obs: torch.Tensor,
                             mask: Optional[torch.Tensor] = None,
                             eps: float = 1e-8) -> torch.Tensor:
    """
    应用模约束（与ptypy的projection_update_generalized对齐）
    
    在频域中用观测幅度替换预测幅度，保持相位不变。
    支持掩模：在掩模外的区域保持原值不变。
    
    公式: C_new = ((1-mask) + mask * sqrt(I_obs) / |C|) * C
    
    Args:
        exit_wave_fft: 出射波的FFT (..., H, W) complex
        I_obs: 观测强度 (..., H, W) 或 (..., 1, H, W)
        mask: 可选的有效像素掩模，1表示有效，0表示无效
        eps: 数值稳定常数
        
    Returns:
        约束后的FFT (..., H, W) complex
    """
    # 处理I_obs的维度
    if I_obs.dim() > exit_wave_fft.dim():
        I_obs = I_obs.squeeze(-3)  # 移除通道维度
    
    # 确保eps是float
    if not isinstance(eps, (float, int)):
        if torch.is_tensor(eps) and eps.numel() == 1:
            eps = float(eps.item())
        else:
            eps = 1e-8
    
    # 计算观测幅度
    fmag = torch.sqrt(torch.clamp(I_obs, min=0.0))
    
    # 计算预测幅度
    af = torch.abs(exit_wave_fft)
    
    # 计算缩放因子: fm = sqrt(I_obs) / |C|
    if mask is None:
        # 没有掩模：直接替换幅度
        fm = fmag / (af + eps)
    else:
        # 有掩模：掩模内替换，掩模外保持原值
        # fm = (1 - mask) + mask * fmag / (af + eps)
        fm = (1.0 - mask) + mask * fmag / (af + eps)
    
    # 应用约束
    exit_wave_fft_new = fm * exit_wave_fft
    
    return exit_wave_fft_new


def apply_freq_constrain(Exit_wave: torch.Tensor, I_obs: torch.Tensor, 
                        fft_pad: int = 0, eps: float = 1e-8,
                        propagator: Optional[PtychoPropagator] = None,
                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    应用频域约束（更新版本，与ptypy对齐）
    
    Args:
        Exit_wave: 出射波 (..., H, W) complex
        I_obs: 观测强度 (..., H, W) 或 (..., 1, H, W)
        fft_pad: FFT零填充大小
        eps: 数值稳定常数
        propagator: 可选的传播器
        mask: 可选的有效像素掩模
        
    Returns:
        约束后的出射波 (..., H, W) complex
    """
    # 零填充
    if fft_pad > 0:
        pad_i = int(fft_pad)
        pad = (pad_i, pad_i, pad_i, pad_i)
        Exit_wave = F.pad(Exit_wave.real, pad) + 1j * F.pad(Exit_wave.imag, pad)
    
    # 前向传播到频域
    if propagator is not None:
        exit_wave_fft = propagator.fw(Exit_wave)
    else:
        # 后备：简单FFT（使用ortho归一化保持一致性）
        exit_wave_fft = fft.fftshift(fft.fft2(Exit_wave, norm='ortho'), dim=(-2, -1))
    
    # 处理I_obs维度
    I_obs_squeezed = I_obs.squeeze(-3) if I_obs.dim() > Exit_wave.dim() else I_obs
    
    # 应用模约束
    exit_wave_fft_new = apply_modulus_constraint(exit_wave_fft, I_obs_squeezed, mask, eps)
    
    # 后向传播回空间域
    if propagator is not None:
        exit_wave_new = propagator.bw(exit_wave_fft_new)
    else:
        # 后备：简单IFFT
        exit_wave_new = fft.ifft2(fft.ifftshift(exit_wave_fft_new, dim=(-2, -1)), norm='ortho')
    
    return exit_wave_new


# ============================================================================
# 广义投影更新函数（与ptypy对齐）
# ============================================================================

def projection_update_generalized(exit_wave: torch.Tensor,
                                   overlap: torch.Tensor,
                                   I_obs: torch.Tensor,
                                   a: float,
                                   b: float,
                                   c: float,
                                   propagator: Optional[PtychoPropagator] = None,
                                   mask: Optional[torch.Tensor] = None,
                                   eps: float = 1e-8,
                                   pbound: Optional[float] = None) -> Tuple[torch.Tensor, float, float]:
    """
    广义投影更新（与ptypy的projection_update_generalized严格对齐）
    
    实现通用的投影更新公式，可通过参数a, b, c配置不同算法:
    
    .. math::
        \\psi^{j+1} = [(1-a-b) + a O + b F (c O + (1-c) 1)](\\psi^{j})
    
    其中:
    - O 是重叠约束 (overlap constraint): O(psi) = P * object
    - F 是傅里叶约束 (Fourier constraint): 用观测幅度替换预测幅度
    
    简化后的更新公式:
        psi_input = (1-c) * exit + c * overlap
        psi_fourier = F(psi_input)  # 应用傅里叶约束
        delta = b * psi_fourier + a * overlap - (a+b) * exit
        exit_new = exit + delta
    
    不同算法的参数设置:
    - ePIE/AP (Alternating Projections): a=0, b=1, c=1
    - DM (Difference Map, alpha=1): a=-1, b=1, c=2
    - DM (一般形式): a=-alpha, b=1, c=1+alpha
    - RAAR: a=1-2*beta, b=beta, c=2
    
    参考: ptypy/engines/utils.py - projection_update_generalized
    
    Args:
        exit_wave: 出射波 (..., H, W) complex，当前迭代状态
        overlap: 重叠约束结果 (..., H, W) complex，即 P * O
        I_obs: 观测强度 (..., H, W) 或 (..., 1, H, W)
        a: 重叠约束系数
        b: 傅里叶约束系数
        c: 傅里叶约束输入的重叠混合系数
        propagator: 可选的传播器
        mask: 可选的探测器有效像素掩模 (1=有效, 0=无效)
        eps: 数值稳定常数
        pbound: 功率边界，如果误差低于此值则跳过傅里叶约束
        
    Returns:
        (exit_new, err_fmag, err_exit):
        - exit_new: 更新后的出射波
        - err_fmag: 傅里叶幅度误差
        - err_exit: 出射波更新量的误差
    """
    # 处理I_obs维度
    if I_obs.dim() > exit_wave.dim():
        I_obs = I_obs.squeeze(-3)
    
    # 计算傅里叶约束的输入: psi_input = (1-c) * exit + c * overlap
    psi_input = (1.0 - c) * exit_wave + c * overlap
    
    # 前向传播到频域
    if propagator is not None:
        f = propagator.fw(psi_input)
    else:
        f = fft.fftshift(fft.fft2(psi_input, norm='ortho'), dim=(-2, -1))
    
    # 计算预测和观测幅度
    af2 = torch.abs(f) ** 2  # 预测强度
    af = torch.sqrt(af2 + eps)  # 预测幅度
    fmag = torch.sqrt(torch.clamp(I_obs, min=0.0))  # 观测幅度
    
    # 计算傅里叶幅度偏差
    fdev = af - fmag
    
    # 计算误差 (与ptypy一致)
    if mask is not None:
        err_fmag = torch.sum(mask * fdev**2) / (torch.sum(mask) + eps)
    else:
        err_fmag = torch.mean(fdev**2)
    err_fmag_val = float(err_fmag.detach().cpu().item())
    
    # 确定是否应用傅里叶约束
    if pbound is not None and err_fmag_val <= pbound:
        # 在功率边界内，不应用傅里叶约束
        # delta = (a + b*c) * (overlap - exit)
        delta = (a + b * c) * (overlap - exit_wave)
        exit_new = exit_wave + delta
        err_exit = torch.mean(torch.abs(delta) ** 2)
        return exit_new, err_fmag_val, float(err_exit.detach().cpu().item())
    
    # 计算幅度缩放因子 fm
    if mask is None:
        # 无掩模: fm = fmag / af
        fm = fmag / (af + eps)
    else:
        # 有掩模: fm = (1-mask) + mask * fmag / af
        # 掩模外保持原幅度，掩模内替换为观测幅度
        fm = (1.0 - mask) + mask * fmag / (af + eps)
    
    # 应用功率边界的幅度调整 (如果指定了pbound且误差超过边界)
    if pbound is not None and err_fmag_val > pbound:
        renorm = np.sqrt(pbound / err_fmag_val)
        if mask is None:
            fm = (fmag + fdev * renorm) / (af + eps)
        else:
            fm = (1.0 - mask) + mask * (fmag + fdev * renorm) / (af + eps)
    
    # 应用幅度约束
    f_constrained = fm * f
    
    # 后向传播回空间域
    if propagator is not None:
        psi_fourier = propagator.bw(f_constrained)
    else:
        psi_fourier = fft.ifft2(fft.ifftshift(f_constrained, dim=(-2, -1)), norm='ortho')
    
    # 计算更新量: delta = b * psi_fourier + a * overlap - (a+b) * exit
    delta = b * psi_fourier + a * overlap - (a + b) * exit_wave
    
    # 更新出射波
    exit_new = exit_wave + delta
    
    # 计算出射波误差
    err_exit = torch.mean(torch.abs(delta) ** 2)
    
    return exit_new, err_fmag_val, float(err_exit.detach().cpu().item())


def get_algorithm_coefficients(algorithm: str, alpha: float = 1.0, beta: float = 0.75) -> Tuple[float, float, float]:
    """
    获取不同算法的投影更新系数
    
    Args:
        algorithm: 算法名称 ('pie', 'dm', 'raar', 'ap')
        alpha: DM算法的alpha参数 (默认1.0)
        beta: RAAR算法的beta参数 (默认0.75)
        
    Returns:
        (a, b, c) 系数元组
    """
    algorithm = algorithm.lower()
    
    if algorithm in ('pie', 'epie', 'ap'):
        # ePIE / Alternating Projections
        # a=0, b=1, c=1
        return 0.0, 1.0, 1.0
    
    elif algorithm == 'dm':
        # Difference Map
        # a=-alpha, b=1, c=1+alpha
        return -alpha, 1.0, 1.0 + alpha
    
    elif algorithm == 'raar':
        # Relaxed Averaged Alternating Reflections
        # a=1-2*beta, b=beta, c=2
        return 1.0 - 2.0 * beta, beta, 2.0
    
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. "
                        f"Supported: 'pie', 'dm', 'raar', 'ap'")


# ============================================================================
# 梯度引导函数
# ============================================================================

def compute_guidence_gradient(O_patch: torch.Tensor, x_t: torch.Tensor, P_patch: torch.Tensor, 
                              I_obs: torch.Tensor, positions: torch.Tensor = None, 
                              grad_type: str = 'poisson', 
                              beta: float = 1.0, fft_pad: int = 0,
                              eps: float = 1e-8, mini_batch: int = 1,
                              propagator: Optional[PtychoPropagator] = None) -> torch.Tensor:
    """
    计算引导梯度
    
    Args:
        O_patch: 样品复场 (B,2,H,W)
        x_t: 需要梯度的张量
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度
        positions: 位置索引
        grad_type: 梯度类型 ('poisson', 'sqrt_mse', 'norm2')
        beta: 缩放因子
        fft_pad: FFT零填充
        eps: 数值稳定常数
        mini_batch: 小批量大小
        propagator: 可选的传播器
        
    Returns:
        引导梯度
    """
    x = O_patch
    x_i = x_t
    assert x_i.requires_grad, "x_i 必须是 requires_grad=True"
    
    H, W = I_obs.shape[-2:]
    B, C, Hx, Wx = x.shape
    num_frames = I_obs.shape[0] if I_obs.dim() == 4 else 1

    total_loss = x_t.new_zeros(())
    if positions is not None and I_obs.dim() == 4 and I_obs.shape[0] == len(positions):
        pos_chunks = positions.split(mini_batch)
        for i, pos_batch in enumerate(pos_chunks):
            for j, pos in enumerate(pos_batch):
                h0 = int(pos[0]) - H // 2
                h1 = h0 + H
                w0 = int(pos[1]) - W // 2
                w1 = w0 + W
                # 边界安全裁剪并零填充
                src_h0 = max(h0, 0)
                src_h1 = min(h1, Hx)
                src_w0 = max(w0, 0)
                src_w1 = min(w1, Wx)
                O_patch_mini = x.new_zeros((B, C, H, W))
                if src_h1 > src_h0 and src_w1 > src_w0:
                    dst_h0 = src_h0 - h0
                    dst_h1 = dst_h0 + (src_h1 - src_h0)
                    dst_w0 = src_w0 - w0
                    dst_w1 = dst_w0 + (src_w1 - src_w0)
                    O_patch_mini[..., dst_h0:dst_h1, dst_w0:dst_w1] = x[..., src_h0:src_h1, src_w0:src_w1]
                I_pred_mini = forward_intensity_patch(O_patch_mini, P_patch, fft_pad, propagator)
                idx = i * mini_batch + j
                I_obs_mini = I_obs[idx].unsqueeze(0)
                # 计算损失
                if grad_type == 'poisson':
                    per_loss = poisson_nll(I_pred_mini, I_obs_mini, eps, reduction='mean')
                elif grad_type == 'sqrt_mse':
                    per_loss = sqrt_mse(I_pred_mini, I_obs_mini, eps, reduction='mean')
                elif grad_type == 'norm2':
                    per_loss = norm2(I_pred_mini, I_obs_mini)
                else:
                    raise ValueError(f"Unsupported grad_type: {grad_type}")
                total_loss = total_loss + per_loss
    else:
        I_pred = forward_intensity_patch(x, P_patch, fft_pad, propagator)
        if grad_type == 'poisson':
            per_loss = poisson_nll(I_pred, I_obs, eps, reduction='mean')
        elif grad_type == 'sqrt_mse':
            per_loss = sqrt_mse(I_pred, I_obs, eps, reduction='mean')
        elif grad_type == 'norm2':
            per_loss = norm2(I_pred, I_obs)
        else:
            raise ValueError(f"Unsupported grad_type: {grad_type}")
        total_loss = total_loss + per_loss

    loss = total_loss / max(1, num_frames)
    (grad,) = torch.autograd.grad(loss, x_i, retain_graph=False)
    step_size = beta / (loss.detach() + 1e-8)
    return step_size * grad


# ============================================================================
# 数据一致性梯度函数（与ptypy对齐）
# ============================================================================

def compute_exit_wave(O_patch: torch.Tensor, P_patch: torch.Tensor) -> torch.Tensor:
    """
    计算出射波
    
    Args:
        O_patch: 样品复场 (B,H,W) complex 或 (B,2,H,W)
        P_patch: 探针复场 (B,H,W) complex 或 (B,2,H,W)
        
    Returns:
        出射波 (B,H,W) complex
    """
    if O_patch.is_complex():
        O_complex = O_patch
    else:
        O_complex = to_complex(O_patch)
    if P_patch.is_complex():
        P_complex = P_patch
    else:
        P_complex = to_complex(P_patch)
    
    return O_complex * P_complex


def compute_exit_wave_fft(O_patch: torch.Tensor, P_patch: torch.Tensor,
                          propagator: Optional[PtychoPropagator] = None) -> torch.Tensor:
    """
    计算出射波的频域表示
    
    Args:
        O_patch: 样品复场
        P_patch: 探针复场
        propagator: 可选的传播器
        
    Returns:
        出射波FFT (B,2,H,W)
    """
    O_complex = to_complex(O_patch)
    P_complex = to_complex(P_patch)
    psi = O_complex * P_complex
    
    if propagator is not None:
        psi_fft = propagator.fw(psi)
    else:
        psi_fft = fft.fftshift(fft.fft2(psi, norm='ortho'), dim=(-2,-1))
    
    return to_2ch(psi_fft)


def compute_freq_constrain_pie_gradient(O_global: torch.Tensor, P_patch: torch.Tensor,
                                        I_obs: torch.Tensor, positions: torch.Tensor = None, 
                                        beta: float = 2.0, fft_pad: int = 0,
                                        eps: float = 1e-8,
                                        propagator: Optional[PtychoPropagator] = None,
                                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    [DEPRECATED] 计算PIE风格的频域约束梯度
    
    .. deprecated::
        此函数已弃用，请使用 compute_augmented_projection_gradient(algorithm='pie')
    
    ePIE更新公式:
        O_new = O + alpha * P* (psi' - psi) / max(|P|^2)
    
    其中 psi' 是应用模约束后的出射波。
    
    Args:
        O_global: 全局样品复场 (B,2,M,N)
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度 (N_pos,1,H,W)
        positions: 位置索引 (N_pos,2)
        beta: 更新步长（对应ePIE的alpha）
        fft_pad: FFT零填充
        eps: 数值稳定常数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        
    Returns:
        梯度 (B,M,N) complex
    """
    import warnings
    warnings.warn(
        "compute_freq_constrain_pie_gradient is deprecated, "
        "use compute_augmented_projection_gradient(algorithm='pie') instead.",
        DeprecationWarning,
        stacklevel=2
    )
    H, W = P_patch.shape[-2:]
    if positions is None:
        raise ValueError("positions is None, but positions is required for PIE gradient.")

    O_global_c = to_complex(O_global)
    O_global_new = O_global_c.clone()
    P_patch_complex = to_complex(P_patch)
    
    # ePIE归一化因子: P* / max(|P|^2)
    P_abs2_max = torch.amax(torch.abs(P_patch_complex)**2, dim=(-2,-1), keepdim=True)
    p_norm = P_patch_complex.conj() / (P_abs2_max + eps)
    
    for i, pos in enumerate(positions):
        # 提取当前位置的样品patch
        h0, h1 = int(pos[0]) - H//2, int(pos[0]) + H//2
        w0, w1 = int(pos[1]) - W//2, int(pos[1]) + W//2
        
        O_patch_mini = O_global_new[..., h0:h1, w0:w1]
        
        # 计算出射波
        exit_wave = compute_exit_wave(O_patch_mini, P_patch_complex)
        
        # 获取当前位置的观测强度
        I_obs_i = I_obs[i] if I_obs.dim() == 4 else I_obs
        
        # 应用频域约束
        exit_wave_new = apply_freq_constrain(
            exit_wave, I_obs_i, fft_pad, eps, propagator, mask
        )
        
        # ePIE更新: O_new = O + P* (psi' - psi) / max(|P|^2)
        O_patch_new = O_patch_mini + p_norm * (exit_wave_new - exit_wave)
        O_global_new[..., h0:h1, w0:w1] = O_patch_new
    
    # 梯度 = beta * (O_old - O_new)
    delta_O = O_global_c - O_global_new
    return beta * delta_O


def compute_freq_constrain_dm_gradient(O_global: torch.Tensor, P_patch: torch.Tensor,
                                       I_obs: torch.Tensor, beta: float = 2.0, 
                                       positions: torch.Tensor = None, 
                                       fft_pad: int = 0, eps: float = 1e-8,
                                       propagator: Optional[PtychoPropagator] = None,
                                       mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    [DEPRECATED] 计算DM风格的频域约束梯度
    
    .. deprecated::
        此函数已弃用，请使用 compute_augmented_projection_gradient(algorithm='dm')
    
    DM更新公式（简化版，probe已知）:
        Wave_global = Σ P* · psi'_i
        P_global = Σ |P|^2
        O_new = Wave_global / P_global
    
    Args:
        O_global: 全局样品复场 (B,2,M,N)
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度 (N_pos,1,H,W)
        beta: 梯度缩放因子
        positions: 位置索引 (N_pos,2)
        fft_pad: FFT零填充
        eps: 数值稳定常数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        
    Returns:
        梯度 (B,M,N) complex
    """
    import warnings
    warnings.warn(
        "compute_freq_constrain_dm_gradient is deprecated, "
        "use compute_augmented_projection_gradient(algorithm='dm') instead.",
        DeprecationWarning,
        stacklevel=2
    )
    if positions is None:
        raise ValueError("positions is None, but positions is required for DM gradient.")
    
    H, W = P_patch.shape[-2:]
    M, N = O_global.shape[-2:]
    
    # 转换为复数
    O_global_c = to_complex(O_global)
    P_patch_complex = to_complex(P_patch)
    P_conj = P_patch_complex.conj()
    P_abs2 = torch.abs(P_patch_complex) ** 2
    
    # 初始化累积数组
    Wave_global = torch.zeros_like(O_global_c)
    P_global = torch.zeros(O_global_c.shape, dtype=O_global_c.real.dtype, device=O_global_c.device)
    
    for i, pos in enumerate(positions):
        h0, h1 = int(pos[0]) - H//2, int(pos[0]) + H//2
        w0, w1 = int(pos[1]) - W//2, int(pos[1]) + W//2
        
        # 提取patch
        O_patch = O_global_c[..., h0:h1, w0:w1]
        
        # 计算出射波
        exit_wave = compute_exit_wave(O_patch, P_patch_complex)
        
        # 获取观测强度
        I_obs_i = I_obs[i] if I_obs.dim() == 4 else I_obs
        
        # 应用频域约束
        exit_wave_constrained = apply_freq_constrain(
            exit_wave, I_obs_i, fft_pad, eps, propagator, mask
        )
        
        # 累积: Wave += P* · psi', P_norm += |P|^2
        Wave_global[..., h0:h1, w0:w1] += exit_wave_constrained * P_conj
        P_global[..., h0:h1, w0:w1] += P_abs2
    
    # 稳定除法
    tau = torch.maximum(
        torch.tensor(float(eps), device=P_global.device, dtype=P_global.dtype),
        1e-6 * P_global.max()
    )
    P_global_safe = torch.clamp(P_global, min=tau)
    
    # 计算新的样品估计
    O_global_new = Wave_global / P_global_safe
    
    # 覆盖掩模：低覆盖区域不更新
    valid = P_global > tau
    O_global_new = torch.where(valid, O_global_new, O_global_c)
    
    # 梯度 = beta * (O_old - O_new)
    O_global_diff = O_global_c - O_global_new
    return beta * O_global_diff


def compute_freq_constrain_dm2_gradient(O_global: torch.Tensor, P_patch: torch.Tensor,
                                        I_obs: torch.Tensor, beta: float = 2.0, 
                                        positions: torch.Tensor = None, 
                                        fft_pad: int = 0, eps: float = 1e-8,
                                        propagator: Optional[PtychoPropagator] = None,
                                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    [DEPRECATED] 计算DM2风格的频域约束梯度（完整DM迭代）
    
    .. deprecated::
        此函数已弃用，请使用 compute_augmented_projection_gradient(algorithm='dm')
        新实现使用与ptypy完全一致的projection_update_generalized公式。
    
    与ptypy的projection_update_generalized对齐，使用DM系数 a=-1, b=1, c=2
    
    Args:
        O_global: 全局样品复场 (B,2,M,N)
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度 (N_pos,1,H,W)
        beta: 梯度缩放因子
        positions: 位置索引 (N_pos,2)
        fft_pad: FFT零填充
        eps: 数值稳定常数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        
    Returns:
        梯度 (B,M,N) complex
    """
    import warnings
    warnings.warn(
        "compute_freq_constrain_dm2_gradient is deprecated, "
        "use compute_augmented_projection_gradient(algorithm='dm') instead.",
        DeprecationWarning,
        stacklevel=2
    )
    if positions is None:
        raise ValueError("positions is None, but positions is required for DM gradient.")
    
    H, W = P_patch.shape[-2:]
    
    # 转换为复数
    O_global_c = to_complex(O_global)
    P_patch_complex = to_complex(P_patch)
    P_conj = P_patch_complex.conj()
    P_abs2 = torch.abs(P_patch_complex) ** 2
    
    # DM系数 (alpha=1): a=-1, b=1, c=2
    # 对应公式: psi_input = (1-c)*exit + c*O*P = -exit + 2*O*P
    # df = b*bw(fm*fw(psi_input)) + a*O*P - (a+b)*exit
    #    = bw(fm*fw(psi_input)) - O*P
    
    # 初始化累积数组
    Wave_global = torch.zeros_like(O_global_c)
    P_global = torch.zeros(O_global_c.shape, dtype=O_global_c.real.dtype, device=O_global_c.device)
    
    # 存储exit waves用于DM更新
    exit_dict = {}
    
    for i, pos in enumerate(positions):
        h0, h1 = int(pos[0]) - H//2, int(pos[0]) + H//2
        w0, w1 = int(pos[1]) - W//2, int(pos[1]) + W//2
        
        O_patch = O_global_c[..., h0:h1, w0:w1]
        
        # 当前出射波 (作为exit的初始值，这里假设exit = O*P)
        exit_wave = compute_exit_wave(O_patch, P_patch_complex)
        exit_dict[i] = exit_wave
        
        # DM输入: psi_input = (1-c)*exit + c*O*P = -exit + 2*O*P = O*P (当exit=O*P时)
        # 更一般的情况下应该维护独立的exit状态，这里简化处理
        overlap = O_patch * P_patch_complex
        psi_input = 2 * overlap - exit_wave  # = overlap when exit=overlap
        
        # 前向传播
        if propagator is not None:
            f = propagator.fw(psi_input)
        else:
            f = fft.fftshift(fft.fft2(psi_input, norm='ortho'), dim=(-2,-1))
        
        # 获取观测强度
        I_obs_i = I_obs[i] if I_obs.dim() == 4 else I_obs
        I_obs_squeezed = I_obs_i.squeeze(-3) if I_obs_i.dim() > f.dim() else I_obs_i
        
        # 应用模约束
        f_constrained = apply_modulus_constraint(f, I_obs_squeezed, mask, eps)
        
        # 后向传播
        if propagator is not None:
            psi_constrained = propagator.bw(f_constrained)
        else:
            psi_constrained = fft.ifft2(fft.ifftshift(f_constrained, dim=(-2,-1)), norm='ortho')
        
        # DM更新: df = psi_constrained - overlap (简化形式)
        # 新的exit: exit_new = exit + df
        exit_new = exit_wave + (psi_constrained - overlap)
        
        # 累积
        Wave_global[..., h0:h1, w0:w1] += exit_new * P_conj
        P_global[..., h0:h1, w0:w1] += P_abs2
    
    # 稳定除法
    tau = torch.maximum(
        torch.tensor(float(eps), device=P_global.device, dtype=P_global.dtype),
        1e-6 * P_global.max()
    )
    P_global_safe = torch.clamp(P_global, min=tau)
    
    O_global_new = Wave_global / P_global_safe
    
    # 覆盖掩模
    valid = P_global > tau
    O_global_new = torch.where(valid, O_global_new, O_global_c)
    
    O_global_diff = O_global_c - O_global_new
    return beta * O_global_diff


def compute_augmented_projection_gradient(O_global: torch.Tensor, 
                                           P_patch: torch.Tensor,
                                           I_obs: torch.Tensor, 
                                           positions: torch.Tensor,
                                           algorithm: str = 'pie',
                                           alpha: float = 1.0,
                                           beta_raar: float = 0.75,
                                           step_scale: float = 1.0,
                                           eps: float = 1e-8,
                                           propagator: Optional[PtychoPropagator] = None,
                                           mask: Optional[torch.Tensor] = None,
                                           pbound: Optional[float] = None,
                                           exit_waves: Optional[Dict[int, torch.Tensor]] = None,
                                           return_exit_waves: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
    """
    计算基于广义投影更新的梯度（与ptypy严格对齐）
    
    这是一个统一的函数，可以处理PIE、DM和RAAR算法，使用与ptypy相同的数学公式。
    
    对于PIE (ePIE):
        使用 a=0, b=1, c=1 的投影更新
        物体更新: O_new = O + alpha * P* (psi' - psi) / max(|P|^2)
    
    对于DM (Difference Map):
        使用 a=-alpha, b=1, c=1+alpha 的投影更新
        物体更新: O_new = sum(P* psi') / sum(|P|^2)
    
    对于RAAR:
        使用 a=1-2*beta, b=beta, c=2 的投影更新
    
    参考:
    - ptypy/engines/projectional.py - DM engine
    - ptypy/engines/stochastic.py - EPIE engine
    - ptypy/engines/utils.py - projection_update_generalized
    
    Args:
        O_global: 全局样品复场 (B,2,M,N) 或 (B,M,N) complex
        P_patch: 探针复场 (B,2,H,W) 或 (B,H,W) complex
        I_obs: 观测强度 (N_pos,1,H,W) 或 (N_pos,H,W)
        positions: 位置索引 (N_pos,2)
        algorithm: 算法类型 ('pie', 'dm', 'raar')
        alpha: DM算法的alpha参数 (默认1.0)
        beta_raar: RAAR算法的beta参数 (默认0.75)
        step_scale: 梯度缩放因子
        eps: 数值稳定常数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        pbound: 可选的功率边界
        exit_waves: 可选的出射波状态字典 {位置索引: exit_wave}
                   如果提供，则使用该状态；否则初始化为 P*O
        return_exit_waves: 是否返回更新后的出射波状态
        
    Returns:
        如果 return_exit_waves=False:
            梯度 (B,2,M,N)
        如果 return_exit_waves=True:
            (梯度, 更新后的exit_waves字典)
    """
    if positions is None:
        raise ValueError("positions is required for augmented projection gradient.")
    
    H, W = P_patch.shape[-2:]
    
    # 转换为复数
    O_global_c = to_complex(O_global) if not O_global.is_complex() else O_global
    P_patch_c = to_complex(P_patch) if not P_patch.is_complex() else P_patch
    
    # 获取算法系数
    a, b, c = get_algorithm_coefficients(algorithm, alpha, beta_raar)
    
    # 初始化输出
    algorithm_lower = algorithm.lower()
    
    if algorithm_lower in ('pie', 'epie', 'ap'):
        # PIE风格: 直接更新物体
        O_global_new = O_global_c.clone()
        P_conj = P_patch_c.conj()
        P_abs2_max = torch.amax(torch.abs(P_patch_c)**2, dim=(-2,-1), keepdim=True)
        p_norm = P_conj / (P_abs2_max + eps)
        
        new_exit_waves = {} if return_exit_waves else None
        
        for i, pos in enumerate(positions):
            h0, h1 = int(pos[0]) - H//2, int(pos[0]) + H//2
            w0, w1 = int(pos[1]) - W//2, int(pos[1]) + W//2
            
            # 提取当前patch
            O_patch = O_global_new[..., h0:h1, w0:w1]
            
            # 计算重叠约束
            overlap = O_patch * P_patch_c
            
            # 获取或初始化出射波状态
            if exit_waves is not None and i in exit_waves:
                exit_wave = exit_waves[i]
            else:
                exit_wave = overlap.clone()
            
            # 获取当前观测强度
            I_obs_i = I_obs[i] if I_obs.dim() >= 3 and I_obs.shape[0] > 1 else I_obs
            
            # 应用广义投影更新
            exit_new, _, _ = projection_update_generalized(
                exit_wave, overlap, I_obs_i, a, b, c,
                propagator, mask, eps, pbound
            )
            
            if return_exit_waves:
                new_exit_waves[i] = exit_new
            
            # PIE更新: O_new = O + P* (exit' - overlap) / max(|P|^2)
            # 注意: 这里使用step_scale作为ePIE的alpha参数
            O_patch_new = O_patch + step_scale * p_norm * (exit_new - overlap)
            O_global_new[..., h0:h1, w0:w1] = O_patch_new
        
        # 计算梯度 = O_old - O_new
        gradient = O_global_c - O_global_new
        
    else:
        # DM/RAAR风格: 累积更新
        Wave_global = torch.zeros_like(O_global_c)
        P_global = torch.zeros(O_global_c.shape, dtype=O_global_c.real.dtype, device=O_global_c.device)
        
        P_conj = P_patch_c.conj()
        P_abs2 = torch.abs(P_patch_c) ** 2
        
        new_exit_waves = {} if return_exit_waves else None
        
        for i, pos in enumerate(positions):
            h0, h1 = int(pos[0]) - H//2, int(pos[0]) + H//2
            w0, w1 = int(pos[1]) - W//2, int(pos[1]) + W//2
            
            # 提取当前patch
            O_patch = O_global_c[..., h0:h1, w0:w1]
            
            # 计算重叠约束
            overlap = O_patch * P_patch_c
            
            # 获取或初始化出射波状态
            if exit_waves is not None and i in exit_waves:
                exit_wave = exit_waves[i]
            else:
                exit_wave = overlap.clone()
            
            # 获取当前观测强度
            I_obs_i = I_obs[i] if I_obs.dim() >= 3 and I_obs.shape[0] > 1 else I_obs
            
            # 应用广义投影更新
            exit_new, _, _ = projection_update_generalized(
                exit_wave, overlap, I_obs_i, a, b, c,
                propagator, mask, eps, pbound
            )
            
            if return_exit_waves:
                new_exit_waves[i] = exit_new
            
            # 累积: Wave += P* * exit_new, P_norm += |P|^2
            Wave_global[..., h0:h1, w0:w1] += exit_new * P_conj
            P_global[..., h0:h1, w0:w1] += P_abs2
        
        # 稳定除法
        tau = torch.maximum(
            torch.tensor(float(eps), device=P_global.device, dtype=P_global.dtype),
            1e-6 * P_global.max()
        )
        P_global_safe = torch.clamp(P_global, min=tau)
        
        # 计算新的物体估计
        O_global_new = Wave_global / P_global_safe
        
        # 覆盖掩模：低覆盖区域不更新
        valid = P_global > tau
        O_global_new = torch.where(valid, O_global_new, O_global_c)
        
        # 计算梯度 = step_scale * (O_old - O_new)
        gradient = step_scale * (O_global_c - O_global_new)
    
    # 转换为2通道格式
    gradient_2ch = to_2ch(gradient)
    
    if return_exit_waves:
        return gradient_2ch, new_exit_waves
    return gradient_2ch


def compute_dc_gradient(O_patch: torch.Tensor, P_patch: torch.Tensor, 
                       I_obs: torch.Tensor, positions: torch.Tensor = None,
                       grad_type: str = 'pie', beta: float = 2.0,
                       fft_pad: int = 0, eps: float = 1e-8,
                       propagator: Optional[PtychoPropagator] = None,
                       mask: Optional[torch.Tensor] = None,
                       alpha: float = 1.0,
                       use_unified: bool = True) -> torch.Tensor:
    """
    计算数据一致性损失对O_patch的梯度
    
    此函数是对新统一函数 compute_augmented_projection_gradient 的封装，
    同时保持向后兼容性。
    
    Args:
        O_patch: 样品复场 (B,2,H,W)
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度 (B,1,H,W) or (N,1,H,W)
        positions: 位置 (N,2) or None
        grad_type: 算法类型:
            - 'pie': ePIE算法 (a=0, b=1, c=1)
            - 'dm': Difference Map算法 (a=-alpha, b=1, c=1+alpha)
            - 'dm2': 同'dm' (向后兼容)
            - 'raar': RAAR算法 (a=1-2*beta_raar, b=beta_raar, c=2)
        beta: 梯度缩放因子 (step_scale)
        fft_pad: FFT零填充 (在新实现中未使用，保留以向后兼容)
        eps: 数值稳定参数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        alpha: DM算法的alpha参数 (默认1.0)
        use_unified: 是否使用新的统一实现 (默认True)
        
    Returns:
        梯度 (B,2,H,W)
    """
    # 映射grad_type到algorithm
    type_mapping = {
        'pie': 'pie',
        'dm': 'dm',
        'dm2': 'dm',  # dm2 现在使用与dm相同的实现
        'raar': 'raar'
    }
    
    if grad_type not in type_mapping:
        raise ValueError(f"Unsupported grad_type: {grad_type}. "
                        f"Supported: {list(type_mapping.keys())}")
    
    algorithm = type_mapping[grad_type]
    
    if use_unified:
        # 使用新的统一实现
        return compute_augmented_projection_gradient(
            O_global=O_patch,
            P_patch=P_patch,
            I_obs=I_obs,
            positions=positions,
            algorithm=algorithm,
            alpha=alpha,
            step_scale=beta,
            eps=eps,
            propagator=propagator,
            mask=mask
        )
    else:
        # 向后兼容: 使用旧实现
        if grad_type == 'pie':
            grad = compute_freq_constrain_pie_gradient(
                O_patch, P_patch, I_obs, positions, beta, fft_pad, eps, propagator, mask
            )
            grad = to_2ch(grad)
        elif grad_type == 'dm':
            grad = compute_freq_constrain_dm_gradient(
                O_patch, P_patch, I_obs, beta, positions, fft_pad, eps, propagator, mask
            )
            grad = to_2ch(grad)
        elif grad_type == 'dm2':
            grad = compute_freq_constrain_dm2_gradient(
                O_patch, P_patch, I_obs, beta, positions, fft_pad, eps, propagator, mask
            )
            grad = to_2ch(grad)
        else:
            raise ValueError(f"Unsupported grad type: {grad_type}")
        
        return grad


def dc_inner_loop(x_prev: torch.Tensor, P_patch: torch.Tensor, I_obs: torch.Tensor, 
                  positions: torch.Tensor,
                  dc_type: str, dc_lr: float, dc_steps: int, beta: float = 2.0, 
                  fft_pad: int = 0, eps: float = 1e-8,
                  propagator: Optional[PtychoPropagator] = None,
                  mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    数据一致性内环：梯度下降步骤
    
    Args:
        x_prev: 当前样品估计 (B,2,H,W)
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度 (B,1,H,W) or (N,1,H,W)
        positions: 位置 (N,2) or None
        dc_type: 'pie', 'dm', 或 'dm2'
        dc_lr: 学习率
        dc_steps: 迭代步数
        beta: 梯度缩放因子
        fft_pad: FFT零填充
        eps: 数值稳定参数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        
    Returns:
        (更新后的样品估计, 最后一步的梯度)
    """
    x = x_prev.clone()
    
    for _ in range(dc_steps):
        grad = compute_dc_gradient(
            x, P_patch, I_obs, positions, dc_type, beta, fft_pad, eps, propagator, mask
        )
        
        with torch.no_grad():
            x = x - dc_lr * grad
    
    return x.detach(), grad


# ============================================================================
# 辅助函数
# ============================================================================

def verify_forward_gradient(O_patch: torch.Tensor, P_patch: torch.Tensor, 
                          delta: float = 1e-4,
                          propagator: Optional[PtychoPropagator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    验证正演模型梯度的正确性（数值检验）
    
    Args:
        O_patch: 样品复场 (1,2,H,W)
        P_patch: 探针复场 (1,2,H,W)
        delta: 数值差分步长
        propagator: 可选的传播器
        
    Returns:
        (analytical_grad, numerical_grad) 解析梯度和数值梯度
    """
    O_patch = O_patch.clone().requires_grad_(True)
    
    I_pred = forward_intensity_patch(O_patch, P_patch, propagator=propagator)
    loss = I_pred.sum()
    
    (analytical_grad,) = torch.autograd.grad(loss, O_patch, retain_graph=True)
    
    numerical_grad = torch.zeros_like(O_patch)
    with torch.no_grad():
        for b in range(O_patch.shape[0]):
            for c in range(O_patch.shape[1]):
                for i in range(O_patch.shape[2]):
                    for j in range(O_patch.shape[3]):
                        O_plus = O_patch.clone()
                        O_plus[b, c, i, j] += delta
                        I_plus = forward_intensity_patch(O_plus, P_patch, propagator=propagator)
                        
                        O_minus = O_patch.clone()
                        O_minus[b, c, i, j] -= delta
                        I_minus = forward_intensity_patch(O_minus, P_patch, propagator=propagator)
                        
                        numerical_grad[b, c, i, j] = (I_plus.sum() - I_minus.sum()) / (2 * delta)
    
    return analytical_grad, numerical_grad


def measurement_residual(O_pred: torch.Tensor, P_patch: torch.Tensor, 
                        I_obs: torch.Tensor, fft_pad: int = 0,
                        propagator: Optional[PtychoPropagator] = None) -> float:
    """
    计算测量残差
    
    Args:
        O_pred: 预测样品复场 (B,2,H,W)
        P_patch: 探针复场 (B,2,H,W)
        I_obs: 观测强度 (B,1,H,W)
        fft_pad: FFT零填充
        propagator: 可选的传播器
        
    Returns:
        相对残差
    """
    I_pred = forward_intensity_patch(O_pred, P_patch, fft_pad, propagator)
    
    residual = torch.norm(I_pred - I_obs).item()
    norm = torch.norm(I_obs).item()
    
    return residual / (norm + 1e-8)


def stabilized_division(numerator: torch.Tensor, denominator: torch.Tensor, 
                       eps: float = 1e-8) -> torch.Tensor:
    """
    稳定化复数除法
    
    Args:
        numerator: 分子复数
        denominator: 分母复数
        eps: 稳定化常数
        
    Returns:
        除法结果
    """
    denom_abs2 = torch.abs(denominator) ** 2
    return numerator * torch.conj(denominator) / (denom_abs2 + eps)


def apply_probe_constraints(P_patch: torch.Tensor, 
                           support_mask: torch.Tensor = None) -> torch.Tensor:
    """
    应用探针约束（可选功能）
    
    Args:
        P_patch: 探针复场 (B,2,H,W)
        support_mask: 支撑约束掩码
        
    Returns:
        约束后的探针
    """
    if support_mask is not None:
        P_complex = to_complex(P_patch)
        P_constrained = P_complex * support_mask
        return to_2ch(P_constrained)
    
    return P_patch


# ============================================================================
# 向后兼容的旧函数（保留但标记为deprecated）
# ============================================================================

def compute_exit_wave_fft_constrain_all_pos(O_global: torch.Tensor, P_patch: torch.Tensor, 
                                            I_obs: torch.Tensor, positions: torch.Tensor, 
                                            fft_pad: int = 0, eps: float = 1e-8,
                                            propagator: Optional[PtychoPropagator] = None,
                                            mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """ 
    计算所有位置的出射波并应用频域约束 (DM风格)
    
    [DEPRECATED] 建议使用 compute_freq_constrain_dm_gradient
    
    Args:
        O_global: 全局样品复场 (1,2,M,N)
        P_patch: 探针复场 (1,2,H,W)
        I_obs: 观测强度 (N,1,H,W)
        positions: 位置 (N,2)
        fft_pad: FFT零填充
        eps: 数值稳定常数
        propagator: 可选的传播器
        mask: 可选的探测器掩模
        
    Returns:
        (Wave_global, P_global)
    """
    H, W = P_patch.shape[-2:]
    M, N = O_global.shape[-2:]
    
    P_global = torch.zeros_like(O_global)
    Wave_global = torch.zeros_like(O_global)
    P_global = to_complex(P_global)
    O_global_c = to_complex(O_global)
    P_patch_complex = to_complex(P_patch)
    Wave_global = to_complex(Wave_global)
    
    for i, pos in enumerate(positions):
        h0, h1 = int(pos[0]) - H//2, int(pos[0]) + H//2
        w0, w1 = int(pos[1]) - W//2, int(pos[1]) + W//2
        
        O_patch = O_global_c[:, h0:h1, w0:w1]
        P_global[:, h0:h1, w0:w1] += torch.abs(P_patch_complex) ** 2
        
        exit_wave = compute_exit_wave(O_patch, P_patch_complex)
        
        I_obs_i = I_obs[i] if I_obs.dim() == 4 else I_obs
        exit_wave_constrained = apply_freq_constrain(
            exit_wave, I_obs_i, fft_pad, eps, propagator, mask
        )
        
        Wave_global[:, h0:h1, w0:w1] += exit_wave_constrained * P_patch_complex.conj()
    
    return Wave_global, P_global


def dm_batch_update_object(O_patch_dict: dict, P_patch: torch.Tensor, 
                          Wave_dict: dict, eps: float = 1e-8) -> dict:
    """
    批量更新样品复场
    
    [DEPRECATED] 内部函数，建议使用 compute_freq_constrain_dm_gradient
    """
    O_patch_dict_new = {}
    P_c = P_patch if P_patch.is_complex() else to_complex(P_patch)
    P_conj = torch.conj(P_c)
    P_abs2 = torch.abs(P_c) ** 2
    eps_t = torch.tensor(float(eps), dtype=P_abs2.dtype, device=P_abs2.device)

    keys = list(Wave_dict.keys())
    K = len(keys)
    if K == 0:
        return {}

    wave_c = {}
    sum_all = None
    for k in keys:
        v = Wave_dict[k]
        vc = v if v.is_complex() else to_complex(v)
        wave_c[k] = vc
        sum_all = vc if sum_all is None else sum_all + vc

    N = max(K - 1, 0)
    denom_base = N * P_abs2 + eps_t

    for k in keys:
        if N == 0:
            update_c = torch.zeros_like(wave_c[k])
        else:
            sum_others = sum_all - wave_c[k]
            numerator = sum_others * P_conj
            update_c = numerator / denom_base

        target_like = O_patch_dict.get(k, None)
        if target_like is not None and not target_like.is_complex():
            O_patch_dict_new[k] = to_2ch(update_c)
        else:
            O_patch_dict_new[k] = update_c

    return O_patch_dict_new
