"""
扩散调度器模块

封装diffusers的DDPM和DDIM调度器，提供统一接口。
"""

import torch
from diffusers import DDPMScheduler, DDIMScheduler, PNDMScheduler
from typing import Optional, Union, Dict, Any


class PtychoScheduler:
    """
    Ptychography扩散调度器的统一接口
    """
    
    def __init__(self, 
                 scheduler_type: str = "ddpm",
                 num_train_timesteps: int = 1000,
                 beta_start: float = 0.0001,
                 beta_end: float = 0.02,
                 beta_schedule: str = "linear",
                 clip_sample: bool = False,
                 **kwargs):
        """
        Args:
            scheduler_type: 调度器类型 ("ddpm", "ddim", "pndm")
            num_train_timesteps: 训练时间步数
            beta_start: 噪声调度起始值
            beta_end: 噪声调度结束值
            beta_schedule: 噪声调度策略
            clip_sample: 是否裁剪样本
            **kwargs: 其他调度器参数
        """
        self.scheduler_type = scheduler_type.lower()
        self.num_train_timesteps = num_train_timesteps
        
        # 公共参数
        common_kwargs = {
            "num_train_timesteps": num_train_timesteps,
            "beta_start": beta_start,
            "beta_end": beta_end,
            "beta_schedule": beta_schedule,
            "clip_sample": clip_sample,
            **kwargs
        }
        
        # 创建对应的调度器
        if self.scheduler_type == "ddpm":
            self.scheduler = DDPMScheduler(**common_kwargs)
        elif self.scheduler_type == "ddim":
            self.scheduler = DDIMScheduler(**common_kwargs)
        elif self.scheduler_type == "pndm":
            self.scheduler = PNDMScheduler(**common_kwargs)
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")
    
    def add_noise(self, 
                  original_samples: torch.Tensor,
                  noise: torch.Tensor,
                  timesteps: torch.Tensor) -> torch.Tensor:
        """
        向原始样本添加噪声
        
        Args:
            original_samples: 原始样本 (B, C, H, W)
            noise: 噪声 (B, C, H, W)
            timesteps: 时间步 (B,)
            
        Returns:
            加噪后的样本 (B, C, H, W)
        """
        return self.scheduler.add_noise(original_samples, noise, timesteps)
    
    def step(self,
             model_output: torch.Tensor,
             timestep: int,
             sample: torch.Tensor,
             eta: float = 0.0,
             generator: Optional[torch.Generator] = None,
             return_dict: bool = True) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        执行一步去噪
        
        Args:
            model_output: 模型输出（通常是预测的噪声）
            timestep: 当前时间步
            sample: 当前样本
            eta: DDIM的随机性参数
            generator: 随机数生成器
            return_dict: 是否返回字典
            
        Returns:
            去噪后的样本或包含多个输出的字典
        """
        if self.scheduler_type == "ddim":
            result = self.scheduler.step(
                model_output=model_output,
                timestep=timestep,
                sample=sample,
                eta=eta,
                generator=generator,
                return_dict=True
            )
        else:
            # 对于 DDPM/PNDM 一般默认返回带属性的输出（兼容较新版本）
            result = self.scheduler.step(
                model_output=model_output,
                timestep=timestep,
                sample=sample,
                generator=generator
            )
        
        return result
    
    def set_timesteps(self, 
                     num_inference_steps: int,
                     device: Optional[torch.device] = None):
        """
        设置推理时间步
        
        Args:
            num_inference_steps: 推理步数
            device: 设备
        """
        self.scheduler.set_timesteps(num_inference_steps, device=device)
    
    @property
    def timesteps(self) -> torch.Tensor:
        """获取时间步序列"""
        return self.scheduler.timesteps
    
    @property
    def init_noise_sigma(self) -> float:
        """获取初始噪声sigma"""
        return getattr(self.scheduler, 'init_noise_sigma', 1.0)
    
    def scale_model_input(self, sample: torch.Tensor, timestep: int) -> torch.Tensor:
        """
        缩放模型输入（某些调度器需要）
        
        Args:
            sample: 输入样本
            timestep: 时间步
            
        Returns:
            缩放后的样本
        """
        if hasattr(self.scheduler, 'scale_model_input'):
            return self.scheduler.scale_model_input(sample, timestep)
        else:
            return sample
    
    def get_variance(self, timestep: int, prev_timestep: int = None) -> torch.Tensor:
        """
        获取指定时间步的方差
        
        Args:
            timestep: 当前时间步
            prev_timestep: 前一个时间步
            
        Returns:
            方差值
        """
        if hasattr(self.scheduler, 'get_variance'):
            return self.scheduler.get_variance(timestep, prev_timestep)
        else:
            # 简单估计
            alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
            if prev_timestep is None:
                alpha_prod_t_prev = torch.tensor(1.0)
            else:
                alpha_prod_t_prev = self.scheduler.alphas_cumprod[prev_timestep]
            
            variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
            return variance


def create_noise_scheduler(config: Dict[str, Any]) -> PtychoScheduler:
    """
    从配置创建噪声调度器
    
    Args:
        config: 调度器配置字典
        
    Returns:
        PtychoScheduler实例
    """
    scheduler_type = config.get("type", "ddpm")
    
    # 提取调度器参数
    scheduler_params = {
        "num_train_timesteps": config.get("num_train_timesteps", 1000),
        "beta_start": config.get("beta_start", 0.0001),
        "beta_end": config.get("beta_end", 0.02),
        "beta_schedule": config.get("beta_schedule", "linear"),
        "clip_sample": config.get("clip_sample", False),
    }
    
    # 添加特定调度器的参数
    if scheduler_type == "ddim":
        scheduler_params.update({
            "set_alpha_to_one": config.get("set_alpha_to_one", False),
            "steps_offset": config.get("steps_offset", 0),
        })
    elif scheduler_type == "pndm":
        scheduler_params.update({
            "steps_offset": config.get("steps_offset", 0),
        })
    
    return PtychoScheduler(scheduler_type=scheduler_type, **scheduler_params)


class AdaptiveScheduler:
    """
    自适应调度器：根据重建质量动态调整采样步数
    """
    
    def __init__(self, 
                 base_scheduler: PtychoScheduler,
                 min_steps: int = 20,
                 max_steps: int = 100,
                 quality_threshold: float = 0.01):
        """
        Args:
            base_scheduler: 基础调度器
            min_steps: 最小采样步数
            max_steps: 最大采样步数  
            quality_threshold: 质量阈值（重建残差）
        """
        self.base_scheduler = base_scheduler
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.quality_threshold = quality_threshold
    
    def adaptive_timesteps(self, 
                          initial_steps: int,
                          quality_metric: float) -> int:
        """
        根据质量指标自适应调整时间步数
        
        Args:
            initial_steps: 初始步数
            quality_metric: 质量指标（如重建残差）
            
        Returns:
            调整后的步数
        """
        if quality_metric < self.quality_threshold:
            # 质量好，可以减少步数
            new_steps = max(self.min_steps, int(initial_steps * 0.8))
        else:
            # 质量差，增加步数
            new_steps = min(self.max_steps, int(initial_steps * 1.2))
        
        return new_steps