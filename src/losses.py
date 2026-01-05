"""
损失函数模块

包含训练用的噪声预测损失和可选的物理约束损失。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
from .forward import forward_intensity_patch, poisson_nll, sqrt_mse
from .complex import to_complex, amp_phase


class DiffusionLoss(nn.Module):
    """
    扩散模型的噪声预测损失
    """
    
    def __init__(self, 
                 loss_type: str = "mse",
                 reduction: str = "mean",
                 huber_delta: float = 1.0):
        """
        Args:
            loss_type: 损失类型 ("mse", "l1", "huber")
            reduction: 约简方式 ("mean", "sum", "none")
            huber_delta: Huber损失的delta参数
        """
        super().__init__()
        self.loss_type = loss_type.lower()
        self.reduction = reduction
        self.huber_delta = huber_delta
    
    def forward(self, 
                noise_pred: torch.Tensor, 
                noise_target: torch.Tensor) -> torch.Tensor:
        """
        计算噪声预测损失
        
        Args:
            noise_pred: 预测的噪声 (B, 2, H, W)
            noise_target: 目标噪声 (B, 2, H, W)
            
        Returns:
            损失值
        """
        if self.loss_type == "mse":
            loss = F.mse_loss(noise_pred, noise_target, reduction=self.reduction)
        elif self.loss_type == "l1":
            loss = F.l1_loss(noise_pred, noise_target, reduction=self.reduction)
        elif self.loss_type == "huber":
            loss = F.huber_loss(noise_pred, noise_target, 
                              delta=self.huber_delta, reduction=self.reduction)
        else:
            raise ValueError(f"Unsupported loss type: {self.loss_type}")
        
        return loss


class PhysicsLoss(nn.Module):
    """
    物理约束损失：在训练时加入数据一致性约束
    """
    
    def __init__(self, 
                 loss_type: str = "sqrt_mse",
                 weight: float = 0.1,
                 fft_pad: int = 0):
        """
        Args:
            loss_type: 物理损失类型 ("poisson", "sqrt_mse")
            weight: 物理损失权重
            fft_pad: FFT零填充
        """
        super().__init__()
        self.loss_type = loss_type
        self.weight = weight
        self.fft_pad = fft_pad
    
    def forward(self, 
                O_pred: torch.Tensor,
                P_patch: torch.Tensor,
                I_obs: torch.Tensor) -> torch.Tensor:
        """
        计算物理约束损失
        
        Args:
            O_pred: 预测的样品复场 (B, 2, H, W)
            P_patch: 探针复场 (B, 2, H, W)
            I_obs: 观测强度 (B, 1, H, W)
            
        Returns:
            物理损失值
        """
        # 正演计算预测强度
        I_pred = forward_intensity_patch(O_pred, P_patch, self.fft_pad)
        
        # 计算数据一致性损失
        if self.loss_type == "poisson":
            phys_loss = poisson_nll(I_pred, I_obs, reduction='mean')
        elif self.loss_type == "sqrt_mse":
            phys_loss = sqrt_mse(I_pred, I_obs, reduction='mean')
        else:
            raise ValueError(f"Unsupported physics loss type: {self.loss_type}")
        
        return self.weight * phys_loss


class PerceptualLoss(nn.Module):
    """
    感知损失：在复数域的幅度和相位上应用感知约束
    """
    
    def __init__(self, 
                 feature_layers: list = [2, 4],
                 amp_weight: float = 1.0,
                 phase_weight: float = 0.5):
        """
        Args:
            feature_layers: 用于提取特征的层
            amp_weight: 幅度损失权重
            phase_weight: 相位损失权重
        """
        super().__init__()
        self.feature_layers = feature_layers
        self.amp_weight = amp_weight
        self.phase_weight = phase_weight
        
        # 简单的特征提取器（可以替换为预训练的VGG等）
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # layer 1
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # layer 2  
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # layer 3
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # layer 4
        )
        
        # 冻结特征提取器
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def extract_features(self, x: torch.Tensor) -> list:
        """提取多层特征"""
        features = []
        for i, layer in enumerate(self.feature_extractor):
            x = layer(x)
            if i in self.feature_layers:
                features.append(x)
        return features
    
    def forward(self, 
                pred_2ch: torch.Tensor,
                target_2ch: torch.Tensor) -> torch.Tensor:
        """
        计算感知损失
        
        Args:
            pred_2ch: 预测的两通道复数 (B, 2, H, W)
            target_2ch: 目标两通道复数 (B, 2, H, W)
            
        Returns:
            感知损失值
        """
        # 分离幅度和相位
        pred_amp, pred_phase = amp_phase(pred_2ch)
        target_amp, target_phase = amp_phase(target_2ch)
        
        # 幅度感知损失
        pred_amp_feat = self.extract_features(pred_amp.unsqueeze(1))
        target_amp_feat = self.extract_features(target_amp.unsqueeze(1))
        
        amp_loss = 0.0
        for pred_f, target_f in zip(pred_amp_feat, target_amp_feat):
            amp_loss += F.mse_loss(pred_f, target_f)
        
        # 相位感知损失（需要处理相位缠绕）
        phase_diff = torch.remainder(pred_phase - target_phase + torch.pi, 2*torch.pi) - torch.pi
        pred_phase_feat = self.extract_features(phase_diff.unsqueeze(1))
        target_phase_feat = self.extract_features(torch.zeros_like(phase_diff).unsqueeze(1))
        
        phase_loss = 0.0
        for pred_f, target_f in zip(pred_phase_feat, target_phase_feat):
            phase_loss += F.mse_loss(pred_f, target_f)
        
        total_loss = self.amp_weight * amp_loss + self.phase_weight * phase_loss
        return total_loss


class CombinedLoss(nn.Module):
    """
    组合损失：结合扩散损失、物理损失和感知损失
    """
    
    def __init__(self, 
                 diffusion_loss_config: Dict[str, Any],
                 physics_loss_config: Optional[Dict[str, Any]] = None,
                 perceptual_loss_config: Optional[Dict[str, Any]] = None,
                 use_physics: bool = False,
                 use_perceptual: bool = False):
        """
        Args:
            diffusion_loss_config: 扩散损失配置
            physics_loss_config: 物理损失配置
            perceptual_loss_config: 感知损失配置
            use_physics: 是否使用物理损失
            use_perceptual: 是否使用感知损失
        """
        super().__init__()
        
        # 扩散损失（必需）
        self.diffusion_loss = DiffusionLoss(**diffusion_loss_config)
        
        # 物理损失（可选）
        self.use_physics = use_physics
        if use_physics and physics_loss_config:
            self.physics_loss = PhysicsLoss(**physics_loss_config)
        
        # 感知损失（可选）
        self.use_perceptual = use_perceptual
        if use_perceptual and perceptual_loss_config:
            self.perceptual_loss = PerceptualLoss(**perceptual_loss_config)
    
    def forward(self, 
                noise_pred: torch.Tensor,
                noise_target: torch.Tensor,
                x0_pred: Optional[torch.Tensor] = None,
                x0_target: Optional[torch.Tensor] = None,
                P_patch: Optional[torch.Tensor] = None,
                I_obs: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        计算组合损失
        
        Args:
            noise_pred: 预测噪声 (B, 2, H, W)
            noise_target: 目标噪声 (B, 2, H, W)
            x0_pred: 预测的去噪样本 (B, 2, H, W)，物理损失需要
            x0_target: 目标去噪样本 (B, 2, H, W)，感知损失需要
            P_patch: 探针 (B, 2, H, W)，物理损失需要
            I_obs: 观测强度 (B, 1, H, W)，物理损失需要
            
        Returns:
            包含各项损失的字典
        """
        losses = {}
        
        # 扩散损失
        diff_loss = self.diffusion_loss(noise_pred, noise_target)
        losses['diffusion'] = diff_loss
        total_loss = diff_loss
        
        # 物理损失
        if self.use_physics and x0_pred is not None and P_patch is not None and I_obs is not None:
            phys_loss = self.physics_loss(x0_pred, P_patch, I_obs)
            losses['physics'] = phys_loss
            total_loss = total_loss + phys_loss
        
        # 感知损失
        if self.use_perceptual and x0_pred is not None and x0_target is not None:
            perc_loss = self.perceptual_loss(x0_pred, x0_target)
            losses['perceptual'] = perc_loss
            total_loss = total_loss + perc_loss
        
        losses['total'] = total_loss
        return losses


def create_loss_function(config: Dict[str, Any]) -> CombinedLoss:
    """
    从配置创建损失函数
    
    Args:
        config: 损失函数配置
        
    Returns:
        CombinedLoss实例
    """
    # 扩散损失配置
    diffusion_config = {
        "loss_type": config.get("diffusion_type", "mse"),
        "reduction": config.get("reduction", "mean"),
        "huber_delta": config.get("huber_delta", 1.0)
    }
    
    # 物理损失配置
    physics_config = None
    use_physics = config.get("use_physics", False)
    if use_physics:
        physics_config = {
            "loss_type": config.get("physics_type", "sqrt_mse"),
            "weight": config.get("physics_weight", 0.1),
            "fft_pad": config.get("fft_pad", 0)
        }
    
    # 感知损失配置
    perceptual_config = None
    use_perceptual = config.get("use_perceptual", False)
    if use_perceptual:
        perceptual_config = {
            "feature_layers": config.get("perceptual_layers", [2, 4]),
            "amp_weight": config.get("amp_weight", 1.0),
            "phase_weight": config.get("phase_weight", 0.5)
        }
    
    return CombinedLoss(
        diffusion_loss_config=diffusion_config,
        physics_loss_config=physics_config,
        perceptual_loss_config=perceptual_config,
        use_physics=use_physics,
        use_perceptual=use_perceptual
    )