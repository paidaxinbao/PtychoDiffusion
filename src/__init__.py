"""
Patch-wise Ptychography × Diffusion Package

基于Diffusers的补丁式衍射层析成像重建系统。
"""

from .complex import to_complex, to_2ch, amp_phase
from .windows import tukey_2d, hann_2d, get_window_2d
from .forward import forward_intensity_patch, local_backproj_sqrtI, poisson_nll, sqrt_mse
from .models import PatchCondEncoder, make_patch_unet, PtychoDiffusionModel
from .schedulers import PtychoScheduler, create_noise_scheduler
from .losses import DiffusionLoss, PhysicsLoss, CombinedLoss, create_loss_function

__version__ = "0.1.0"
__author__ = "Qoder"

__all__ = [
    # Complex utilities
    "to_complex", "to_2ch", "amp_phase",
    
    # Window functions
    "tukey_2d", "hann_2d", "get_window_2d",
    
    # Forward model
    "forward_intensity_patch", "local_backproj_sqrtI", "poisson_nll", "sqrt_mse",
    
    # Models
    "PatchCondEncoder", "make_patch_unet", "PtychoDiffusionModel",
    
    # Schedulers
    "PtychoScheduler", "create_noise_scheduler",
    
    # Losses
    "DiffusionLoss", "PhysicsLoss", "CombinedLoss", "create_loss_function",
]