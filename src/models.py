"""
扩散模型相关组件

包括UNet2DConditionModel和条件编码器的实现。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from typing import Optional, Tuple
from math import sqrt


class PatchCondEncoder(nn.Module):
    """
    将patch条件信息编码为条件向量
    
    可以编码O_init_patch或measurement信息作为条件
    """
    
    def __init__(self, in_ch: int = 2, cond_dim: int = 768, use_attention: bool = False):
        """
        Args:
            in_ch: 输入通道数（通常为2，对应复数的实部虚部）
            cond_dim: 输出条件向量维度
            use_attention: 是否使用注意力机制
        """
        super().__init__()
        self.in_ch = in_ch
        self.cond_dim = cond_dim
        self.use_attention = use_attention
        self.max_tokens = 4096
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(self.max_tokens)
        
        # 卷积特征提取器
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64), 
            nn.GELU(),
            
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        
        # 自注意力层（可选）
        if use_attention:
            self.attention = nn.MultiheadAttention(256, 8, batch_first=True)
        
        # 全局池化和最终投影
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.final_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入条件 (B, in_ch, H, W)
            
        Returns:
            条件向量 (B, 1, cond_dim)
        """
        # 特征提取
        features = self.conv_layers(x)  # (B, 256, H', W')
        
        # 可选的自注意力
        if self.use_attention:
            B, C, H, W = features.shape
            feat_flat = features.view(B, C, H*W)  # (B, C, H*W)
            if feat_flat.shape[2] > self.max_tokens:
                feat_flat = self.adaptive_avg_pool(feat_flat).permute(0, 2, 1)
                feat_att, _ = self.attention(feat_flat, feat_flat, feat_flat)
                features = feat_att.permute(0, 2, 1).view(B, C, int(sqrt(self.max_tokens)), int(sqrt(self.max_tokens)))
            else:
                feat_flat = feat_flat.permute(0, 2, 1)
                feat_att, _ = self.attention(feat_flat, feat_flat, feat_flat)
                features = feat_att.permute(0, 2, 1).view(B, C, H, W)
        
        # 全局池化和投影
        pooled = self.global_pool(features)  # (B, 256, 1, 1)   
        cond = self.final_proj(pooled)  # (B, cond_dim)
        
        return cond.unsqueeze(1)  # (B, 1, cond_dim)


class MultiCondEncoder(nn.Module):
    """
    多模态条件编码器
    
    可以同时编码O_init和measurement信息
    """
    
    def __init__(self, cond_dim: int = 768):
        super().__init__()
        self.o_init_encoder = PatchCondEncoder(in_ch=2, cond_dim=cond_dim//2)
        self.measurement_encoder = PatchCondEncoder(in_ch=1, cond_dim=cond_dim//2)
        self.fusion = nn.Linear(cond_dim, cond_dim)
        
    def forward(self, o_init: torch.Tensor, measurement: torch.Tensor) -> torch.Tensor:
        """
        Args:
            o_init: O_init_patch (B, 2, H, W)
            measurement: sqrt(I_patch) (B, 1, H, W)
            
        Returns:
            融合的条件向量 (B, 1, cond_dim)
        """
        o_cond = self.o_init_encoder(o_init)  # (B, 1, cond_dim//2)
        m_cond = self.measurement_encoder(measurement)  # (B, 1, cond_dim//2)
        
        fused = torch.cat([o_cond, m_cond], dim=-1)  # (B, 1, cond_dim)
        fused = self.fusion(fused.squeeze(1)).unsqueeze(1)  # (B, 1, cond_dim)
        
        return fused


def make_patch_unet(sample_size: int, 
                   base_ch: Tuple[int, ...] = (64, 128, 256, 256),
                   in_ch: int = 2, 
                   out_ch: int = 2, 
                   cross_attention_dim: int = 768,
                   num_attention_heads: int = 8,
                   attention_head_dim: Optional[int] = None,
                   use_pretrained: bool = False,
                   pretrained_path: Optional[str] = None,
                   local_files_only: bool = True,
                   pretrained_subfolder: str = "unet",
                   attn_layers: str = "last2") -> UNet2DConditionModel:
    """
    创建用于patch重建的UNet2DConditionModel
    
    Args:
        sample_size: patch尺寸
        base_ch: 各层通道数
        in_ch: 输入通道数（复数两通道）
        out_ch: 输出通道数（复数两通道）
        cross_attention_dim: 交叉注意力维度
        num_attention_heads: 注意力头数
        attention_head_dim: 每个注意力头的维度
        use_pretrained: 是否使用预训练权重
    Returns:
        配置好的UNet模型
    """
    if attention_head_dim is None:
        attention_head_dim = cross_attention_dim // num_attention_heads
    
    # 确定哪些层使用注意力
    num_layers = len(base_ch)
    down_block_types = []
    up_block_types = []
    
    # 配置注意力层深度："none" | "last1" | "last2" | "all"
    for i in range(num_layers):
        use_attn = False
        if attn_layers == "all":
            use_attn = True
        elif attn_layers == "last1" and i == num_layers - 1:
            use_attn = True
        elif attn_layers == "last2" and i >= num_layers - 2:
            use_attn = True
        else:
            use_attn = False

        if use_attn:
            down_block_types.append("CrossAttnDownBlock2D")
            up_block_types.insert(0, "CrossAttnUpBlock2D")
        else:
            down_block_types.append("DownBlock2D")
            up_block_types.insert(0, "UpBlock2D")
    
    if use_pretrained:
        pretrained_model_name_or_path = pretrained_path if pretrained_path is not None else "runwayml/stable-diffusion-v1-5"
        unet = UNet2DConditionModel.from_pretrained(
            pretrained_model_name_or_path,
            subfolder=pretrained_subfolder,
            local_files_only=local_files_only,
            low_cpu_mem_usage=False,
            ignore_mismatched_sizes=True,
            in_channels=in_ch,
            out_channels=out_ch,
            sample_size=sample_size,
            cross_attention_dim=cross_attention_dim,
        )
    else:
        unet = UNet2DConditionModel(
            sample_size=sample_size,
            in_channels=in_ch,
            out_channels=out_ch,
            block_out_channels=base_ch,
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            cross_attention_dim=cross_attention_dim,
            attention_head_dim=attention_head_dim,
            use_linear_projection=True,
            norm_num_groups=32,
        )
    
    return unet


class PtychoDiffusionModel(nn.Module):
    """
    完整的Ptychography扩散模型
    
    包含UNet和条件编码器
    """
    
    def __init__(self, 
                 sample_size: int = 256,
                 cond_dim: int = 768,
                 use_multi_cond: bool = False,
                 use_pretrained: bool = False):
        super().__init__()
        
        self.unet = make_patch_unet(
            sample_size=sample_size,
            cross_attention_dim=cond_dim,
            use_pretrained=use_pretrained
        )
        
        if use_multi_cond:
            self.cond_encoder = MultiCondEncoder(cond_dim=cond_dim)
        else:
            self.cond_encoder = PatchCondEncoder(
                in_ch=2, 
                cond_dim=cond_dim,
                use_attention=True
            )
        
        self.use_multi_cond = use_multi_cond
    
    def encode_condition(self, o_init: torch.Tensor, 
                        measurement: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        编码条件信息
        
        Args:
            o_init: O_init_patch (B, 2, H, W)
            measurement: 可选的measurement信息 (B, 1, H, W)
            
        Returns:
            条件向量 (B, 1, cond_dim)
        """
        if self.use_multi_cond and measurement is not None:
            return self.cond_encoder(o_init, measurement)
        else:
            return self.cond_encoder(o_init)
    
    def forward(self, 
                sample: torch.Tensor,
                timestep: torch.Tensor,
                encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            sample: 噪声样本 (B, 2, H, W)
            timestep: 时间步 (B,)
            encoder_hidden_states: 条件向量 (B, 1, cond_dim)
            
        Returns:
            预测的噪声 (B, 2, H, W)
        """
        return self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states
        ).sample


class EMAModel(nn.Module):
    """
    指数移动平均模型
    
    用于稳定训练和改善推理质量
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.model = model
        self.shadow = {}
        self.backup = {}
        
        # 初始化shadow参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model: nn.Module):
        """更新EMA参数"""
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # 初始化缺失的shadow，兼容某些DDP/AMP场景下的动态参数
            if name not in self.shadow:
                self.shadow[name] = param.data.detach().clone()
                continue
            shadow_param = self.shadow[name]
            # 对齐设备/精度，避免 CPU/CUDA 或 dtype 不一致
            if shadow_param.device != param.data.device or shadow_param.dtype != param.data.dtype:
                shadow_param = shadow_param.to(device=param.data.device, dtype=param.data.dtype)
            # 原地EMA更新：shadow = decay * shadow + (1 - decay) * param
            shadow_param.mul_(self.decay)
            shadow_param.add_(param.data, alpha=1.0 - self.decay)
            self.shadow[name] = shadow_param
    
    def apply_shadow(self):
        """应用EMA参数"""
        for name, param in self.model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            shadow_param = self.shadow[name]
            if shadow_param.device != param.data.device or shadow_param.dtype != param.data.dtype:
                shadow_param = shadow_param.to(device=param.data.device, dtype=param.data.dtype)
            self.backup[name] = param.data
            param.data = shadow_param
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}