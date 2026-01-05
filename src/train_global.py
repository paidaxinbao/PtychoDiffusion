"""
Patch扩散模型训练脚本

使用DDPM训练条件扩散模型进行ptychography重建。
"""

import os
import argparse
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers import DDPMScheduler
from accelerate import Accelerator, DistributedDataParallelKwargs
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any

from .dataset_patch import create_global_dataloader, PatchTransforms
from .models import make_patch_unet, PatchCondEncoder, EMAModel
from .schedulers import create_noise_scheduler
from .losses import create_loss_function
from .utils import set_seed, save_checkpoint, load_checkpoint, load_state_dict_flexible, AverageMeter
from .metrics import compute_patch_metrics


def check_tensor_health(tensor, name="tensor", log_details=True):
    """
    检查张量的健康状态，返回诊断信息
    
    Returns:
        is_healthy (bool): 是否健康
        info (dict): 诊断信息
    """
    if tensor is None:
        return True, {"status": "None"}
    
    info = {
        "name": name,
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }
    
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()
    
    if has_nan or has_inf:
        info["has_nan"] = has_nan
        info["has_inf"] = has_inf
        info["nan_count"] = torch.isnan(tensor).sum().item() if has_nan else 0
        info["inf_count"] = torch.isinf(tensor).sum().item() if has_inf else 0
        
        # 找出NaN/Inf的位置
        if has_nan:
            nan_indices = torch.nonzero(torch.isnan(tensor))
            info["nan_first_indices"] = nan_indices[0].tolist() if len(nan_indices) > 0 else []
        if has_inf:
            inf_indices = torch.nonzero(torch.isinf(tensor))
            info["inf_first_indices"] = inf_indices[0].tolist() if len(inf_indices) > 0 else []
        
        return False, info
    
    # 如果健康，记录基本统计信息
    try:
        info["min"] = tensor.min().item()
        info["max"] = tensor.max().item()
        info["mean"] = tensor.mean().item()
        info["std"] = tensor.std().item()
    except:
        pass
    
    # 检查是否有极端值（可能导致数值不稳定）
    abs_max = tensor.abs().max().item()
    abs_min = tensor.abs().min().item()
    if abs_max > 1e10:
        info["warning"] = f"Very large values: max={abs_max:.2e}"
    elif abs_max > 0 and abs_max < 1e-10:
        info["warning"] = f"Very small values: max={abs_max:.2e}"
    
    return True, info


def get_lr_scheduler(optimizer, config: Dict[str, Any]):
    """创建学习率调度器"""
    scheduler_type = config.get('type', 'cosine')
    
    if scheduler_type == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingLR
        return CosineAnnealingLR(
            optimizer, 
            T_max=config.get('T_max', 100),
            eta_min=config.get('eta_min', 1e-6)
        )
    elif scheduler_type == 'step':
        from torch.optim.lr_scheduler import StepLR
        return StepLR(
            optimizer,
            step_size=config.get('step_size', 30),
            gamma=config.get('gamma', 0.1)
        )
    elif scheduler_type == 'plateau':
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.get('factor', 0.5),
            patience=config.get('patience', 10),
            verbose=True
        )
    else:
        return None


def create_transforms(config: Dict[str, Any]):
    """创建数据变换"""
    transforms = []
    
    if config.get('random_flip', False):
        transforms.append(PatchTransforms.random_flip)
    
    if config.get('random_rotation', False):
        transforms.append(PatchTransforms.random_rotation)
    
    if config.get('add_noise', False):
        noise_std = config.get('noise_std', 0.01)
        transforms.append(lambda x: PatchTransforms.add_noise(x, noise_std))
    
    if config.get('random_crop', False):
        crop_size = config.get('crop_size', 256)
        transforms.append(lambda x: PatchTransforms.random_crop(x, crop_size))
    
    if len(transforms) == 0:
        return None
    
    def combined_transform(sample):
        for transform in transforms:
            sample = transform(sample)
        return sample
    
    return combined_transform


def train_one_epoch(model, cond_encoder, noise_scheduler, dataloader, 
                   loss_fn, optimizer, lr_scheduler, accelerator, 
                   epoch, config, writer=None):
    """训练一个epoch"""
    model.train()
    cond_encoder.train()
    
    losses = AverageMeter()
    diffusion_losses = AverageMeter()
    physics_losses = AverageMeter()
    grad_norms = AverageMeter()
    
    pbar = tqdm(dataloader, disable=not accelerator.is_local_main_process)
    pbar.set_description(f"Train Epoch {epoch}")
    
    for step, batch in enumerate(pbar):
        # 准备数据
        O_gt = batch['O_patch']  # (B, 2, H, W)
        O_init = batch['O_init_patch']  # (B, 2, H, W)
        
        # 【诊断1】检查输入数据是否有问题
        enable_diagnostics = config.get('enable_diagnostics', False)
        if enable_diagnostics:
            healthy, info = check_tensor_health(O_gt, "O_gt_raw")
            if not healthy:
                print(f"\n[Step {step}] 🔴 INPUT DATA ERROR - O_gt has NaN/Inf!")
                print(f"  Details: {info}")
                print(f"  This batch index: {step}")
                if 'idx' in batch:
                    print(f"  Data indices in batch: {batch['idx']}")
                raise ValueError("Input data O_gt contains NaN/Inf - DATA PROBLEM!")
            
            healthy, info = check_tensor_health(O_init, "O_init_raw")
            if not healthy:
                print(f"\n[Step {step}] 🔴 INPUT DATA ERROR - O_init has NaN/Inf!")
                print(f"  Details: {info}")
                print(f"  This batch index: {step}")
                if 'idx' in batch:
                    print(f"  Data indices in batch: {batch['idx']}")
                raise ValueError("Input data O_init contains NaN/Inf - DATA PROBLEM!")
            
            # 检查数据范围
            if step % 10 == 0:  # 每10步检查一次
                _, o_gt_info = check_tensor_health(O_gt, "O_gt")
                _, o_init_info = check_tensor_health(O_init, "O_init")
                if 'warning' in o_gt_info or 'warning' in o_init_info:
                    print(f"\n[Step {step}] ⚠️  Data range warning:")
                    if 'warning' in o_gt_info:
                        print(f"  O_gt: {o_gt_info['warning']}")
                    if 'warning' in o_init_info:
                        print(f"  O_init: {o_init_info['warning']}")
        
        # 对齐设备与dtype（兼容混合精度和未prepare的数据加载器）
        unet_device = next(model.parameters()).device
        unet_dtype = next(model.parameters()).dtype
        cond_dtype = next(cond_encoder.parameters()).dtype

        O_gt = O_gt.to(device=unet_device, dtype=unet_dtype)
        O_init = O_init.to(device=unet_device, dtype=cond_dtype)

        batch_size = O_gt.size(0)
        device = unet_device
        
        # 编码条件
        with torch.no_grad():
            cond = cond_encoder(O_init)  # (B, 1, cond_dim)
            # 确保与UNet输入dtype一致
            cond = cond.to(dtype=unet_dtype)
            # 运行时对齐条件维度到UNet交叉注意力维度，防止DDP下属性不可见
            unwrapped = accelerator.unwrap_model(model) if hasattr(accelerator, 'unwrap_model') else model
            target_dim = getattr(getattr(unwrapped, 'config', None), 'cross_attention_dim', cond.shape[-1])
            cur_dim = cond.shape[-1]
            if cur_dim != target_dim:
                if cur_dim < target_dim:
                    pad = cond.new_zeros(cond.shape[:-1] + (target_dim - cur_dim,))
                    cond = torch.cat([cond, pad], dim=-1)
                else:
                    cond = cond[..., :target_dim]
        
        # 随机时间步
        timesteps = torch.randint(
            0, noise_scheduler.scheduler.config.num_train_timesteps,
            (batch_size,), device=device
        ).long()
        
        # 添加噪声
        noise = torch.randn_like(O_gt)
        noisy_O = noise_scheduler.add_noise(O_gt, noise, timesteps)
        
        # Classifier-free guidance训练
        cf_dropout = config['guidance'].get('cf_dropout', 0.1)
        if torch.rand(1).item() < cf_dropout:
            cond_input = None
        else:
            cond_input = cond

        # 当cond被drop时，用零向量替代以匹配cross_attention_dim，避免形状不一致
        if cond_input is None:
            unwrapped = accelerator.unwrap_model(model) if hasattr(accelerator, 'unwrap_model') else model
            target_dim = getattr(getattr(unwrapped, 'config', None), 'cross_attention_dim', cond.shape[-1] if 'cond' in locals() else 768)
            cond_input = torch.zeros((batch_size, 1, target_dim), device=device, dtype=unet_dtype)
        
        # 前向传播
        noise_pred = model(
            sample=noisy_O,
            timestep=timesteps,
            encoder_hidden_states=cond_input
        ).sample
        
        # 【诊断2】检查前向传播输出
        if enable_diagnostics:
            healthy, info = check_tensor_health(noise_pred, "noise_pred")
            if not healthy:
                print(f"\n[Step {step}] 🔴 FORWARD PASS ERROR - noise_pred has NaN/Inf!")
                print(f"  Details: {info}")
                print(f"  Input noisy_O stats: min={noisy_O.min():.6e}, max={noisy_O.max():.6e}, mean={noisy_O.mean():.6e}")
                print(f"  Timesteps: {timesteps.tolist()}")
                raise ValueError("Forward pass output contains NaN/Inf - MODEL PROBLEM!")
        
        # 计算损失
        loss_inputs = {
            'noise_pred': noise_pred,
            'noise_target': noise,
        }
        
        # 如果使用物理损失，需要预测x0
        if config['loss'].get('use_physics', False):
            # 使用调度器的预测x0公式
            alpha_prod_t = noise_scheduler.scheduler.alphas_cumprod[timesteps]
            beta_prod_t = 1 - alpha_prod_t
            
            # x0 = (noisy_x - sqrt(beta) * noise) / sqrt(alpha)
            x0_pred = (noisy_O - beta_prod_t.sqrt().view(-1, 1, 1, 1) * noise_pred) / alpha_prod_t.sqrt().view(-1, 1, 1, 1)
            
            loss_inputs.update({
                'x0_pred': x0_pred,
                'x0_target': O_gt,
            })
        
        losses_dict = loss_fn(**loss_inputs)
        loss = losses_dict['total']
        
        # 【诊断3】检查损失值
        if enable_diagnostics:
            healthy, info = check_tensor_health(loss, "loss")
            if not healthy:
                print(f"\n[Step {step}] 🔴 LOSS ERROR - loss has NaN/Inf!")
                print(f"  Details: {info}")
                print(f"  Loss components: {losses_dict}")
                for key, val in loss_inputs.items():
                    h, i = check_tensor_health(val, key)
                    print(f"  {key}: healthy={h}, info={i}")
                raise ValueError("Loss contains NaN/Inf - likely DATA or MODEL PROBLEM!")
        
        # 累积梯度与优化步骤
        with accelerator.accumulate(model):
            accelerator.backward(loss)
            
            # 计算梯度统计信息（在梯度裁剪之前）
            grad_stats = {}
            if accelerator.sync_gradients:
                total_norm = 0.0
                grad_max = 0.0
                grad_min = float('inf')
                num_params = 0
                has_nan_grad = False
                nan_param_names = []
                
                # 【诊断4】检查梯度是否有NaN
                param_dict = dict(list(model.named_parameters()) + list(cond_encoder.named_parameters()))
                for name, p in param_dict.items():
                    if p.grad is not None:
                        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                            has_nan_grad = True
                            nan_param_names.append(name)
                            if enable_diagnostics:
                                print(f"\n[Step {step}] 🔴 GRADIENT NaN/Inf detected in parameter: {name}")
                                print(f"  Grad shape: {p.grad.shape}")
                                print(f"  NaN count: {torch.isnan(p.grad).sum().item()}")
                                print(f"  Inf count: {torch.isinf(p.grad).sum().item()}")
                        
                        param_norm = p.grad.data.norm(2).item()
                        total_norm += param_norm ** 2
                        grad_max = max(grad_max, p.grad.data.abs().max().item())
                        grad_min = min(grad_min, p.grad.data.abs().min().item())
                        num_params += 1
                
                if has_nan_grad and enable_diagnostics:
                    print(f"\n[Step {step}] 🔴 GRADIENT ERROR - Found NaN/Inf in {len(nan_param_names)} parameters!")
                    print(f"  Affected parameters: {nan_param_names[:5]}...")  # 只显示前5个
                    print(f"  Loss value: {loss.item()}")
                    raise ValueError("Gradients contain NaN/Inf after backward pass!")
                
                total_norm = total_norm ** 0.5
                grad_norms.update(total_norm, 1)
                grad_stats = {
                    'total_norm': total_norm,
                    'grad_max': grad_max,
                    'grad_min': grad_min,
                    'num_params': num_params,
                    'has_nan': has_nan_grad
                }
            
            if config.get('grad_clip_norm', 0) > 0 and accelerator.sync_gradients:
                accelerator.clip_grad_norm_(
                    list(model.parameters()) + list(cond_encoder.parameters()),
                    config['grad_clip_norm']
                )
            optimizer.step()
            optimizer.zero_grad()
            if lr_scheduler is not None and config.get('lr_scheduler_step') == 'step' and accelerator.sync_gradients:
                lr_scheduler.step()
        
        # 记录损失
        losses.update(loss.item(), batch_size)
        diffusion_losses.update(losses_dict['diffusion'].item(), batch_size)
        
        if 'physics' in losses_dict:
            physics_losses.update(losses_dict['physics'].item(), batch_size)
        
        # 更新进度条
        postfix = {
            'loss': f"{losses.avg:.4f}",
            'diff': f"{diffusion_losses.avg:.4f}",
            'lr': f"{optimizer.param_groups[0]['lr']:.2e}",
            'grad': f"{grad_norms.avg:.2e}" if grad_norms.count > 0 else "N/A"
        }
        
        # 如果检测到NaN梯度，添加警告标记
        if grad_stats.get('has_nan', False):
            postfix['⚠️'] = 'NaN_GRAD'
        
        pbar.set_postfix(postfix)
        
        # 记录到tensorboard
        if accelerator.is_local_main_process and writer is not None and step % config.get('log_interval', 50) == 0:
            global_step = epoch * len(dataloader) + step
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/diffusion_loss', losses_dict['diffusion'].item(), global_step)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
            
            # 记录梯度信息
            if grad_stats:
                writer.add_scalar('train/grad_norm', grad_stats['total_norm'], global_step)
                writer.add_scalar('train/grad_max', grad_stats['grad_max'], global_step)
                writer.add_scalar('train/grad_min', grad_stats['grad_min'], global_step)
            
            if 'physics' in losses_dict:
                writer.add_scalar('train/physics_loss', losses_dict['physics'].item(), global_step)
    
    return losses.avg


def validate(model, cond_encoder, noise_scheduler, dataloader, 
            loss_fn, accelerator, epoch, config, writer=None):
    """验证模型"""
    model.eval()
    cond_encoder.eval()
    
    losses = AverageMeter()
    metrics = {
        'rmse': AverageMeter(),
        'psnr': AverageMeter(),
        'ssim': AverageMeter()
    }
    
    pbar = tqdm(dataloader, disable=not accelerator.is_local_main_process)
    pbar.set_description(f"Val Epoch {epoch}")
    
    with torch.no_grad():
        for batch in pbar:
            O_gt = batch['O_patch']
            O_init = batch['O_init_patch']

            # 对齐设备与dtype（兼容混合精度）
            unet_device = next(model.parameters()).device
            unet_dtype = next(model.parameters()).dtype
            cond_dtype = next(cond_encoder.parameters()).dtype

            O_gt = O_gt.to(device=unet_device, dtype=unet_dtype)
            O_init = O_init.to(device=unet_device, dtype=cond_dtype)
            
            batch_size = O_gt.size(0)
            device = unet_device
            
            # 编码条件
            cond = cond_encoder(O_init)
            cond = cond.to(dtype=unet_dtype)
            unwrapped = accelerator.unwrap_model(model) if hasattr(accelerator, 'unwrap_model') else model
            target_dim = getattr(getattr(unwrapped, 'config', None), 'cross_attention_dim', cond.shape[-1])
            cur_dim = cond.shape[-1]
            if cur_dim != target_dim:
                if cur_dim < target_dim:
                    pad = cond.new_zeros(cond.shape[:-1] + (target_dim - cur_dim,))
                    cond = torch.cat([cond, pad], dim=-1)
                else:
                    cond = cond[..., :target_dim]
            
            # 随机时间步
            timesteps = torch.randint(
                0, noise_scheduler.scheduler.config.num_train_timesteps,
                (batch_size,), device=device
            ).long()
            
            # 添加噪声和预测
            noise = torch.randn_like(O_gt)
            noisy_O = noise_scheduler.add_noise(O_gt, noise, timesteps)
            
            noise_pred = model(
                sample=noisy_O,
                timestep=timesteps,
                encoder_hidden_states=cond
            ).sample
            
            # 计算损失
            loss_inputs = {'noise_pred': noise_pred, 'noise_target': noise}
            losses_dict = loss_fn(**loss_inputs)
            loss = losses_dict['total']
            
            losses.update(loss.item(), batch_size)
            
            # 计算重建质量指标（使用预测的x0）
            alpha_prod_t = noise_scheduler.scheduler.alphas_cumprod[timesteps]
            beta_prod_t = 1 - alpha_prod_t
            x0_pred = (noisy_O - beta_prod_t.sqrt().view(-1, 1, 1, 1) * noise_pred) / alpha_prod_t.sqrt().view(-1, 1, 1, 1)
            
            # 计算指标
            batch_metrics = compute_patch_metrics(x0_pred, O_gt)
            for key, value in batch_metrics.items():
                if key in metrics:
                    metrics[key].update(value, batch_size)
            
            pbar.set_postfix({
                'loss': f"{losses.avg:.4f}",
                'rmse': f"{metrics['rmse'].avg:.4f}",
                'psnr': f"{metrics['psnr'].avg:.2f}"
            })
    
    # 记录验证结果
    if accelerator.is_local_main_process and writer is not None:
        writer.add_scalar('val/loss', losses.avg, epoch)
        writer.add_scalar('val/rmse', metrics['rmse'].avg, epoch)
        writer.add_scalar('val/psnr', metrics['psnr'].avg, epoch)
        writer.add_scalar('val/ssim', metrics['ssim'].avg, epoch)
    
    return losses.avg, metrics

def validate_ddpm():
    pass


def main(config_path: str):
    """主训练函数"""
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 设置种子
    set_seed(config['seed'])
    
    # 初始化accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    precision = 'no'
    if config.get('amp', False):
        precision = config.get('amp_precision', 'fp16')  # 'fp16' or 'bf16'
    accelerator = Accelerator(
        mixed_precision=precision,
        gradient_accumulation_steps=config.get('grad_accum_steps', 1),
        kwargs_handlers=[ddp_kwargs]
    )
    
    device = accelerator.device
    
    # 初始化tensorboard
    writer = None
    if accelerator.is_local_main_process:
        log_dir = os.path.join(config.get('log_dir', './runs'), config.get('exp_name', 'patch_train'))
        writer = SummaryWriter(log_dir=log_dir)
    
    # 创建数据集
    train_transform = create_transforms(config.get('data_augment', {}))
    
    train_loader = create_global_dataloader(
        config['data'],
        split='train',
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        transform=train_transform,
        shuffle=True,
        pin_memory=config['pin_memory'],
    )
    
    val_loader = create_global_dataloader(
        config['data'],
        split='test',
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        transform=train_transform,
        shuffle=False,
        pin_memory=config['pin_memory'],
    )
    
    # 创建模型
    unet = make_patch_unet(
        sample_size=config['patch_size'],
        cross_attention_dim=config.get('cond_dim', 768),
        base_ch=tuple(config.get('base_ch', (64, 128, 256, 256))),
        num_attention_heads=config.get('num_attention_heads', 8),
        attention_head_dim=config.get('attention_head_dim', None),
        attn_layers=config.get('attn_layers', 'last2'),
        use_pretrained=config.get('use_pretrained', False),
        pretrained_path=config.get('pretrained_path', None),
        local_files_only=config.get('local_files_only', True),
        pretrained_subfolder=config.get('pretrained_subfolder', 'unet')
    )
    
    # 启用内存高效注意力（优先使用Torch 2.x SDPA，其次xFormers）
    try:
        from diffusers.models.attention_processor import AttnProcessor2_0
        if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            unet.set_attn_processor(AttnProcessor2_0())
    except Exception:
        try:
            unet.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
    
    # 启用梯度检查点以降低显存
    try:
        unet.enable_gradient_checkpointing()
    except Exception:
        pass
    
    cond_encoder = PatchCondEncoder(
        in_ch=2,
        cond_dim=config.get('cond_dim', 768),
        use_attention=config.get('use_cond_attention', True)
    )
    
    # 创建调度器和损失
    noise_scheduler = create_noise_scheduler(config['scheduler'])
    loss_fn = create_loss_function(config['loss'])
    
    # 创建优化器
    params = list(unet.parameters()) + list(cond_encoder.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=config['lr'],
        weight_decay=config.get('weight_decay', 0.01),
        betas=config.get('betas', (0.9, 0.999))
    )
    
    # 创建学习率调度器
    lr_scheduler = None
    if 'lr_scheduler' in config:
        lr_scheduler = get_lr_scheduler(optimizer, config['lr_scheduler'])
    
    # EMA模型（在accelerator.prepare之后再初始化，确保设备/精度/参数名一致）
    ema_model = None
    
    # 准备accelerator
    unet, cond_encoder, optimizer = accelerator.prepare(
        unet, cond_encoder, optimizer
    )
    
    # 如果是标准DataLoader，直接prepare；如果是混合数据集，稍后在训练循环中处理
    if not hasattr(train_loader, 'get_loader'):
        train_loader = accelerator.prepare(train_loader)
    if not hasattr(val_loader, 'get_loader'):
        val_loader = accelerator.prepare(val_loader)
    
    if lr_scheduler is not None:
        lr_scheduler = accelerator.prepare(lr_scheduler)
    
    # 现在再构建EMA，使用解包后的模型，避免DDP前缀和设备不一致
    if config.get('use_ema', False):
        ema_model = EMAModel(accelerator.unwrap_model(unet), decay=config.get('ema_decay', 0.999))
    
    # 加载检查点（如果存在）
    start_epoch = 0
    best_val_loss = float('inf')
    
    finetune_from = config.get('finetune_from')
    resume_from = config.get('resume_from')
    if finetune_from and resume_from:
        raise ValueError("Config error: set only one of finetune_from or resume_from (not both).")

    # 1) finetune_from: 只加载模型权重，从 epoch=0 开始（不恢复 optimizer / lr_scheduler）
    # 适用于“微调”：数据很少（甚至每个目录只有1条），希望从预训练/已训 ckpt 重新跑一个短训练（例如 epochs=5）
    if finetune_from:
        checkpoint = load_checkpoint(finetune_from)
        load_state_dict_flexible(unet, checkpoint['unet'], strict=True)
        load_state_dict_flexible(cond_encoder, checkpoint['cond_encoder'], strict=True)
        start_epoch = 0
        best_val_loss = float('inf')

    # 2) resume_from: 真正意义上的断点续训（恢复 optimizer / lr_scheduler / epoch）
    elif resume_from:
        checkpoint = load_checkpoint(resume_from)
        load_state_dict_flexible(unet, checkpoint['unet'], strict=True)
        load_state_dict_flexible(cond_encoder, checkpoint['cond_encoder'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if lr_scheduler is not None and 'lr_scheduler' in checkpoint:
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

        # 防止“resume后已完成训练”导致静默退出
        if start_epoch >= int(config['epochs']):
            raise ValueError(
                f"Nothing to train: resume checkpoint epoch={checkpoint.get('epoch')} "
                f"-> start_epoch={start_epoch}, but config.epochs={config['epochs']}. "
                f"If you want to fine-tune from this checkpoint starting at epoch 0, "
                f"use config.finetune_from instead of resume_from, or increase epochs."
            )
    
    # 训练循环
    for epoch in range(start_epoch, config['epochs']):
        # 获取当前epoch的训练数据加载器
        if hasattr(train_loader, 'get_loader'):
            # 混合数据集模式
            current_train_loader = train_loader.get_loader(epoch)
        else:
            # 标准数据加载器模式  
            current_train_loader = train_loader
        
        # 训练
        train_loss = train_one_epoch(
            unet, cond_encoder, noise_scheduler, current_train_loader,
            loss_fn, optimizer, lr_scheduler, accelerator, epoch, config, writer
        )
        
        # 更新EMA
        if ema_model is not None:
            ema_model.update(accelerator.unwrap_model(unet))
        
        # 获取当前epoch的验证数据加载器
        if hasattr(val_loader, 'get_loader'):
            # 混合数据集模式
            current_val_loader = val_loader.get_loader(epoch)
        else:
            # 标准数据加载器模式
            current_val_loader = val_loader
        
        # 验证
        val_loss, val_metrics = validate(
            unet, cond_encoder, noise_scheduler, current_val_loader,
            loss_fn, accelerator, epoch, config, writer
        )
        
        # 学习率调度
        if lr_scheduler is not None and config.get('lr_scheduler_step') == 'epoch':
            if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler.step(val_loss)
            else:
                lr_scheduler.step()
        
        # 保存检查点
        if accelerator.is_local_main_process:
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
            
            checkpoint = {
                'epoch': epoch,
                'unet': accelerator.get_state_dict(unet),
                'cond_encoder': accelerator.get_state_dict(cond_encoder),
                'optimizer': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'config': config
            }
            
            if lr_scheduler is not None:
                checkpoint['lr_scheduler'] = lr_scheduler.state_dict()
            
            if ema_model is not None:
                checkpoint['ema'] = ema_model.shadow
            
            # 保存最新和最佳模型
            save_checkpoint(checkpoint, is_best, config.get('checkpoint_dir', './experiments'))
            
            # 定期保存
            if (epoch + 1) % config.get('save_interval', 10) == 0:
                save_path = os.path.join(
                    config.get('checkpoint_dir', './experiments'),
                    f'checkpoint_epoch_{epoch}.pt'
                )
                torch.save(checkpoint, save_path)
    
    # 结束训练
    if accelerator.is_local_main_process and writer is not None:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Ptychography Diffusion Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()
    
    main(args.config)
