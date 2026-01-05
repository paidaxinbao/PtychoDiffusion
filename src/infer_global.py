"""
Patch扩散模型推理脚本

使用DDIM采样进行单patch重建，结合数据一致性约束。
支持与ptypy对齐的物理传播模型。
"""

import os
import argparse
import yaml
import torch
import numpy as np
from tqdm import tqdm
from typing import Dict, Optional, List, Tuple

from .models import make_patch_unet, PatchCondEncoder
from .schedulers import create_noise_scheduler
from .forward import (
    dc_inner_loop, local_backproj_sqrtI, compute_guidence_gradient,
    PtychoPropagator, create_propagator_from_params
)
from .utils import load_checkpoint, load_state_dict_flexible, set_seed
from .metrics import compute_patch_metrics
from .viz import visualize_patch_result

from .cond import Generate_iObj

# 以滑窗方式运行UNet，降低峰值显存占用，仅在UNet前向采用分块，x本身保持整图尺寸
def predict_eps_tiled(unet, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor,
                      tile_size: int = 512, overlap: int = 64) -> torch.Tensor:
    """
    使用重叠滑窗对整图进行UNet预测，并对重叠区域做计数平均融合。
    仅UNet前向采用分块；不改变x的尺寸，确保与位置坐标一致。
    """
    B, C, H, W = x.shape
    # 防御：tile_size 不应小于 1，overlap 需 < tile_size
    tile_h = max(1, min(tile_size, H))
    tile_w = max(1, min(tile_size, W))
    ov_h = max(0, min(overlap, tile_h - 1))
    ov_w = max(0, min(overlap, tile_w - 1))
    stride_h = max(1, tile_h - ov_h)
    stride_w = max(1, tile_w - ov_w)

    eps_accum = torch.zeros_like(x)
    weight = torch.zeros((1, 1, H, W), device=x.device, dtype=x.dtype)

    i_starts = list(range(0, max(1, H - tile_h + 1), stride_h))
    if not i_starts or i_starts[-1] != H - tile_h:
        i_starts.append(max(0, H - tile_h))
    j_starts = list(range(0, max(1, W - tile_w + 1), stride_w))
    if not j_starts or j_starts[-1] != W - tile_w:
        j_starts.append(max(0, W - tile_w))

    with torch.no_grad():
        for i0 in i_starts:
            i1 = i0 + tile_h
            for j0 in j_starts:
                j1 = j0 + tile_w
                x_tile = x[..., i0:i1, j0:j1]
                eps_tile = unet(x_tile, t, encoder_hidden_states=cond).sample
                eps_accum[..., i0:i1, j0:j1] += eps_tile
                weight[..., i0:i1, j0:j1] += 1.0

    eps = eps_accum / weight
    return eps

#TODO： 带条件引导的DDIM需要进行修改。
#需要改为用迭代算法中的频域约束来计算梯度条件引导。
def classifier_free_guidance_step(model, x, t, cond, scheduler, I_patch, P_patch, pos_for_ops, config, 
                                   propagator: Optional[PtychoPropagator] = None,
                                   mask: Optional[torch.Tensor] = None):
    """
    带梯度引导的DDIM步骤
    
    Args:
        model: UNet模型
        x: 当前样本 (B, 2, H, W)
        t: 时间步
        cond: 条件向量 (B, 1, cond_dim)
        scheduler: 扩散调度器
        I_patch: 观测强度 (N_scans, 1, H, W)
        P_patch: 探针复场 (1, 2, H, W)
        pos_for_ops: 位置 (N_scans, 2)
        config: 配置
        propagator: 可选的物理传播器（与ptypy对齐）
        mask: 可选的探测器掩模
        
    Returns:
        去噪后的样本
    """
    total_steps = len(scheduler.timesteps)
    alpha_bar_t = scheduler.scheduler.alphas_cumprod[t]
    alpha_bar_t_prime = scheduler.scheduler.alphas_cumprod[t - 1]
    alpha_t = scheduler.scheduler.alphas[t]
    beta_t = scheduler.scheduler.betas[t]
    sigma_t = scheduler.scheduler._get_variance(t, t-1)
    z_t = torch.randn_like(x)
    
    # 有条件预测（支持分块UNet前向）
    tile_cfg = config.get('tile', None)
    if tile_cfg is not None:
        eps_cond = predict_eps_tiled(
            model, x, t, cond,
            tile_size=int(tile_cfg.get('size', 512)),
            overlap=int(tile_cfg.get('overlap', 64))
        )
    else:
        eps_cond = model(x, t, encoder_hidden_states=cond).sample
    
    # DDIM步骤
    result = scheduler.step(model_output=eps_cond, timestep=t, sample=x)
    x_prime = result.prev_sample
    x_hat0 = (x + (1 - alpha_bar_t) * eps_cond) / alpha_bar_t.sqrt()

    # 使用sigmoid函数，使得在前中期去噪，梯度引导都很弱，然后到最后阶段逐步增强。
    guidance_scale = config['guidance']['scale'] * torch.sigmoid(30 * (t / total_steps - 0.8))
    with torch.enable_grad():
        guidance_grad = compute_guidence_gradient(
            x_hat0, x, P_patch, I_patch, pos_for_ops,
            config['guidance']['grad_type'],
            config['guidance']['beta'],
            config['guidance']['fft_pad'],
            config['guidance']['eps'],
            config['guidance']['mini_batch'],
            propagator=propagator
        )
    
    # x_prime_new = alpha_bar_t.sqrt() * (1 - alpha_bar_t_prime) / (1 - alpha_bar_t) * x_prime \
    #     + alpha_bar_t_prime.sqrt() * beta_t / (1 - alpha_bar_t) * x_hat0 + sigma_t * z_t
    
    # 梯度引导
    x_t_minus_1 = x_prime - guidance_scale * guidance_grad
    return x_t_minus_1, guidance_scale * guidance_grad


@torch.no_grad() 
def sample_one_patch(unet, cond_encoder, config, P_patch, I_patch, O_init, positions, device, 
                     save_intermediate=False, intermediate_dir=None,
                     propagator: Optional[PtychoPropagator] = None,
                     mask: Optional[torch.Tensor] = None):
    """
    单patch采样重建
    
    Args:
        unet: UNet扩散模型
        cond_encoder: 条件编码器
        config: 推理配置
        P_patch: 探针复场 (1, 2, H, W)
        I_patch: 观测强度 (N_scans, 1, H, W)
        O_init: 初始猜测 (M, N)
        positions: 位置 (N_scans, 2) or None
        device: 设备
        save_intermediate: 是否保存中间结果
        intermediate_dir: 中间结果保存目录
        propagator: 可选的物理传播器（与ptypy对齐）
        mask: 可选的探测器掩模
        
    Returns:
        重建的样品复场 (1, 2, H, W)
    """
    # 使用整图尺寸进行采样（与 O_init 一致），并对齐到 2^k
    H_img, W_img = O_init.shape[-2], O_init.shape[-1]
    # 估计UNet总体下采样倍数：约为 2^(num_layers-1)
    try:
        num_layers = len(getattr(unet, 'config', None).block_out_channels)
        align_factor = 2 ** max(0, num_layers - 1)
    except Exception:
        align_factor = 8
    pad_h_total = (align_factor - (H_img % align_factor)) % align_factor
    pad_w_total = (align_factor - (W_img % align_factor)) % align_factor
    pad_top = pad_h_total // 2
    pad_bottom = pad_h_total - pad_top
    pad_left = pad_w_total // 2
    pad_right = pad_w_total - pad_left
    H_pad = H_img + pad_h_total
    W_pad = W_img + pad_w_total

    if positions is not None:
        num_pos = positions.shape[0]
        num_patch = I_patch.shape[0]
        if num_pos != num_patch:
            positions = None
    
    # 创建调度器
    scheduler = create_noise_scheduler({
        'type': 'ddim',
        'num_train_timesteps': config['ddim']['num_train_timesteps']
    })
    
    scheduler.set_timesteps(config['ddim']['num_inference_steps'], device=device)
    
    cond = cond_encoder(O_init)
    # 对齐条件向量维度到UNet交叉注意力维度
    target_dim = getattr(getattr(unet, 'config', None), 'cross_attention_dim', cond.shape[-1])
    cur_dim = cond.shape[-1]
    if cur_dim != target_dim:
        if cur_dim < target_dim:
            pad = cond.new_zeros(cond.shape[:-1] + (target_dim - cur_dim,))
            cond = torch.cat([cond, pad], dim=-1)
        else:
            cond = cond[..., :target_dim]
    
    # 初始化随机噪声（对齐后整图尺寸）
    x = torch.randn((1, 2, H_pad, W_pad), device=device)
    x = x * scheduler.init_noise_sigma
    
    # 如果有位置索引，按padding整体偏移（H方向加pad_top，W方向加pad_left）
    pos_for_ops = None
    if positions is not None:
        pos_for_ops = positions.to(device)
        if pos_for_ops.dtype != torch.long:
            pos_for_ops = pos_for_ops.long()
        if pad_h_total > 0 or pad_w_total > 0:
            offset = torch.tensor([pad_top, pad_left], device=device, dtype=pos_for_ops.dtype)
            pos_for_ops = pos_for_ops + offset

    # 创建保存中间结果的目录和列表
    intermediate_results = {'after_guidance': [], 'after_dc': []}
    if save_intermediate and intermediate_dir is not None:
        os.makedirs(intermediate_dir, exist_ok=True)
    
    # 计算保存间隔
    total_steps = len(scheduler.timesteps)
    save_interval = config.get('save_interval', 200)  # 默认每200步保存一次
    # 如果总步数很少，调整保存间隔
    if total_steps < save_interval:
        save_interval = max(1, total_steps // 5)  # 至少保存5个时间点
        if save_intermediate:
            print(f"Total steps ({total_steps}) < save_interval (200), adjusting to {save_interval}")
    
    if save_intermediate:
        print(f"Saving intermediate results every {save_interval} steps (total: {total_steps} steps)")
    
    # DDIM采样循环
    pbar = tqdm(scheduler.timesteps, desc="DDIM Sampling")
    with torch.enable_grad():
        for i, t in enumerate(pbar):
            g_norm = None
            g_norm_guidance = None

            x = x.detach().requires_grad_(True)
            
            x_after_guidance = None
            x_after_dc = None

            # 梯度引导的采样，设置为在前中期去噪，梯度引导都很弱，然后到最后阶段逐步增强。
            if config['guidance']['scale'] > 1.0:
                x, guidance_grad = classifier_free_guidance_step(
                    unet, x, t, cond, scheduler, I_patch, P_patch, pos_for_ops, config,
                    propagator=propagator, mask=mask
                )
                x_after_guidance = x.detach().clone()
                
                # 记录引导梯度大小（平均绝对值）
                try:
                    g_norm_guidance = float(guidance_grad.abs().mean().item())
                except Exception:
                    g_norm_guidance = None
            else:
                # 普通的条件采样（支持分块UNet前向）
                tile_cfg = config.get('tile', None)
                if tile_cfg is not None:
                    eps_pred = predict_eps_tiled(
                        unet, x, t, cond,
                        tile_size=int(tile_cfg.get('size', 512)),
                        overlap=int(tile_cfg.get('overlap', 64))
                    )
                else:
                    eps_pred = unet(x, t, encoder_hidden_states=cond).sample
                result = scheduler.step(model_output=eps_pred, timestep=t, sample=x)
                x = result[0] if isinstance(result, tuple) else (result.prev_sample if hasattr(result, 'prev_sample') else (result.sample if hasattr(result, 'sample') else result))
                x_after_guidance = x.detach().clone()
            
            # 数据一致性步骤
            if config['dc']['steps'] > 0:
                x, grad = dc_inner_loop(
                    x, P_patch, I_patch, pos_for_ops,
                    dc_type=config['dc']['type'],
                    dc_lr=config['dc']['lr'],
                    dc_steps=config['dc']['steps'],
                    fft_pad=config['dc']['fft_pad'],
                    propagator=propagator,
                    mask=mask
                )
                x_after_dc = x.detach().clone()
                
                try:
                    g_norm = float(grad.abs().mean().item())
                except Exception:
                    g_norm = None
            
            # 每隔save_interval步保存中间结果
            if save_intermediate and i % save_interval == 0:
                if x_after_guidance is not None:
                    intermediate_results['after_guidance'].append((i, x_after_guidance.cpu()))
                if x_after_dc is not None:
                    intermediate_results['after_dc'].append((i, x_after_dc.cpu()))
                if i == 0 or (i+1) % (save_interval * 5) == 0:  # 每5个保存点打印一次
                    print(f"\nSaved intermediate results at step {i}")

            # 更新进度条显示（每步）
            postfix = {}
            if g_norm is not None:
                postfix['g_norm'] = f"{g_norm:.3e}"
            if g_norm_guidance is not None:
                postfix['g_norm_guidance'] = f"{g_norm_guidance:.3e}"
            if postfix:
                pbar.set_postfix(postfix)
    
    # 采样结束后去除padding
    if pad_h_total > 0 or pad_w_total > 0:
        x = x[..., pad_top:H_pad - pad_bottom, pad_left:W_pad - pad_right]
        # 同时对中间结果去除padding
        if save_intermediate:
            for idx, (step, x_intermediate) in enumerate(intermediate_results['after_guidance']):
                x_cropped = x_intermediate[..., pad_top:H_pad - pad_bottom, pad_left:W_pad - pad_right]
                intermediate_results['after_guidance'][idx] = (step, x_cropped)
            for idx, (step, x_intermediate) in enumerate(intermediate_results['after_dc']):
                x_cropped = x_intermediate[..., pad_top:H_pad - pad_bottom, pad_left:W_pad - pad_right]
                intermediate_results['after_dc'][idx] = (step, x_cropped)
    
    # 保存中间结果到文件
    if save_intermediate and intermediate_dir is not None:
        intermediate_file = os.path.join(intermediate_dir, 'intermediate_results.pt')
        torch.save(intermediate_results, intermediate_file)
        print(f"\nIntermediate results saved to: {intermediate_file}")
        print(f"  - After guidance: {len(intermediate_results['after_guidance'])} time steps")
        print(f"  - After DC: {len(intermediate_results['after_dc'])} time steps")
        if intermediate_results['after_guidance']:
            steps_guidance = [step for step, _ in intermediate_results['after_guidance']]
            print(f"  - Guidance steps: {steps_guidance}")
        if intermediate_results['after_dc']:
            steps_dc = [step for step, _ in intermediate_results['after_dc']]
            print(f"  - DC steps: {steps_dc}")
    
    if save_intermediate:
        return x, intermediate_results
    else:
        return x

# TODO: 快速采样评估需要修改，现在仅适用于单张patch的情况。需要考虑O_global的情况。
@torch.no_grad()
def adaptive_sampling(unet, cond_encoder, config, P_patch, I_patch, O_init, device):
    """
    自适应采样：根据重建质量动态调整步数
    
    Args:
        unet: UNet模型
        cond_encoder: 条件编码器
        config: 配置
        P_patch: 探针 (1, 2, H, W)
        I_patch: 观测强度 (1, 1, H, W)
        O_init: 初始猜测 (M, N)
        device: 设备
        
    Returns:
        重建结果和采样统计
    """
    from .forward import forward_intensity_patch, sqrt_mse
    
    # 初始采样参数
    initial_steps = config['ddim']['num_inference_steps']
    min_steps = config.get('adaptive', {}).get('min_steps', 20)
    max_steps = config.get('adaptive', {}).get('max_steps', 100)
    quality_threshold = config.get('adaptive', {}).get('quality_threshold', 0.01)
    
    # 快速预采样评估
    quick_config = config.copy()
    quick_config['ddim']['num_inference_steps'] = min_steps
    
    x_quick = sample_one_patch(unet, cond_encoder, quick_config, P_patch, I_patch, O_init, device)
    
    # 评估质量
    I_pred = forward_intensity_patch(x_quick, P_patch)
    residual = sqrt_mse(I_pred, I_patch, reduction='mean').item()
    
    # 调整采样步数
    if residual < quality_threshold:
        # 质量足够好，使用较少步数
        final_steps = min_steps
        x_final = x_quick
    else:
        # 质量不够，增加步数
        final_steps = min(max_steps, int(initial_steps * 1.5))
        final_config = config.copy()
        final_config['ddim']['num_inference_steps'] = final_steps
        x_final = sample_one_patch(unet, cond_encoder, final_config, P_patch, I_patch, O_init, device)
    
    stats = {
        'quick_residual': residual,
        'final_steps': final_steps,
        'steps_saved': initial_steps - final_steps
    }
    
    return x_final, stats


def load_inference_data(data_config: Dict, positions: List[int] = None) -> Dict:
    """
    加载推理数据，包括物理参数用于创建传播器
    
    Args:
        data_config: 数据配置
        positions: 指定位置列表，None表示全部
        
    Returns:
        数据字典，包含：
        - O_global: 全局样品复场
        - O_init: 初始猜测
        - P_patch: 探针
        - positions: 位置
        - I_patches: 衍射图样
        - physics_params: 物理参数字典 (energy, distance, psize, resolution)
        - mask: 探测器掩模（如果存在）
    """
    import h5py
    
    data_items = {
        'O_global': None,
        'O_init': None,
        'P_patch': None,
        'positions': None,
        'I_patches': [],
        'physics_params': {},
        'mask': None
    }
    data_root = data_config['root']
    split = data_config.get('split', 'test')
    file_name = data_config.get('file_name', 'test_data.h5')
    probe_path = data_config.get('probe_path', 'probe.npy')
    data_file = os.path.join(data_root, split, file_name)
    orientation = data_config.get('orientation', 1)

    probe = np.load(probe_path)

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Test data file not found: {data_file}")
    
    with h5py.File(data_file, 'r') as f:
        num_positions = len(f['positions']['positions'])
        
        if positions is None:
            positions = list(range(num_positions))
        
        # 全局样品复场
        O_global = f['Object_fov'][f'Object_fov']

        # 初始猜测
        if 'Object_init' in f:
            O_init = f['Object_init'][f'Object_init']
        else:
            O_init = None

        # 探针
        P_complex = probe  # (H, W) complex
        P_patch = np.stack([P_complex.real, P_complex.imag], axis=0, dtype=np.float32)  # (2, H, W)

        # 位置
        positions = f['positions']['positions']
        positions = np.array(positions)
        positions = positions[positions[:, 0] >= 0]
        positions = positions[positions[:, 1] >= 0]

        # 读取物理参数（用于创建传播器）
        physics_params = {}

        def _parse_spacing_field(field, name: str):
            arr = np.array(field, dtype=np.float64).reshape(-1)
            if arr.size == 0:
                raise ValueError(f"{name} dataset is empty in h5 file")
            if arr.size == 1:
                return float(arr[0])
            if arr.size == 2:
                return float(arr[0]), float(arr[1])
            raise ValueError(f"{name} must be scalar or length-2, got shape {field.shape}")
        
        # 尝试从meta组读取
        if 'meta' in f:
            meta = f['meta']
            if 'energy' in meta:
                physics_params['energy'] = float(np.array(meta['energy']))
            if 'distance' in meta:
                physics_params['distance'] = float(np.array(meta['distance']))
            if 'psize' in meta:
                physics_params['psize'] = _parse_spacing_field(meta['psize'], 'psize')
        
        # 尝试从resolution组读取样品像素尺寸
        if 'resolution' in f:
            res = f['resolution']
            if 'obj_psize' in res:
                physics_params['resolution'] = _parse_spacing_field(res['obj_psize'], 'resolution')
        
        I_patches = []
        H, W = P_patch.shape[-2:]
        for i, pos_idx in enumerate(positions):
            # 加载数据
            I_patch = np.array(f[f'data'][f'frame{i}'])  # (H, W)
            if I_patch.ndim == 2:
                I_patch = I_patch[None, ...]  # (1, H, W)
            # 重要：gen_data.py 里保存的是未归一化 FFT 强度 |FFT|^2，
            # forward.py 的传播器等价于正交归一化（sc=1/sqrt(HW) 或 norm='ortho'），
            # 因此推理时需要将 I 除以 (H*W) 才能与 forward_intensity_patch 的强度标度对齐。
            # I_patch = I_patch / (H * W)
            I_patches.append(torch.from_numpy(I_patch).float())
        I_patches = torch.stack(I_patches, dim=0)

        # 尝试读取或生成探测器掩模
        mask = None
        if 'mask' in f:
            mask = np.array(f['mask'])
            mask = torch.from_numpy(mask).float()
            print(f"Loaded h5 data key 'mask' with shape {mask.shape}")
        elif 'detector_mask' in f:
            mask = np.array(f['detector_mask'])
            mask = torch.from_numpy(mask).float()
            print(f"Loaded h5 data key 'detector_mask' with shape {mask.shape}")
        else:
            thers_hold = 4e9
            # 注意：如果 I_patches 尚未翻转，这里使用的是原始方向的 I[0] 生成 mask
            # 下面会统一进行翻转，所以逻辑是自洽的
            mask = (I_patches[0] > thers_hold)
            mask = 1 - mask.float()
            print(f"Generated mask with thers_hold {thers_hold} and shape {mask.shape}")

        # 统一进行方向调整
        if orientation == 1:
            # same as np.flip_lr
            I_patches = torch.flip(I_patches, dims=[2])
            if mask is not None and mask.dim() >= 2:
                mask = torch.flip(mask, dims=[-1])
        elif orientation == 2:
            # same as np.flip_ud
            I_patches = torch.flip(I_patches, dims=[3])
            if mask is not None and mask.dim() >= 2:
                mask = torch.flip(mask, dims=[-2])
        elif orientation == 3:
            # invert columns, invert rows
            I_patches = torch.flip(I_patches, dims=[2])
            I_patches = torch.flip(I_patches, dims=[3])
            if mask is not None and mask.dim() >= 2:
                mask = torch.flip(mask, dims=[-1])
                mask = torch.flip(mask, dims=[-2])
        elif orientation == 4:
            # transpose (numpy.transpose)
            I_patches = torch.transpose(I_patches, 2, 3)
            if mask is not None and mask.dim() >= 2:
                mask = torch.transpose(mask, -2, -1)
        
        data_items['I_patches'] = I_patches
        
        data_items['physics_params'] = physics_params
        data_items['mask'] = mask

        data_items['O_global'] = torch.from_numpy(np.array(O_global))
        data_items['O_global'] = torch.stack([data_items['O_global'].real, data_items['O_global'].imag], axis=0)
        data_items['O_global'] = data_items['O_global'].to(torch.float32)
        if O_init is not None:
            data_items['O_init'] = torch.from_numpy(np.array(O_init))
            data_items['O_init'] = torch.stack([data_items['O_init'].real, data_items['O_init'].imag], axis=0)
            data_items['O_init'] = data_items['O_init'].to(torch.float32)
        else:
            data_items['O_init'] = None
        data_items['P_patch'] = torch.from_numpy(np.array(P_patch))
        data_items['positions'] = torch.from_numpy(positions)
    
        if O_init is None:
            patterns = data_items['I_patches'].squeeze().numpy()
            probe = torch.complex(data_items['P_patch'][0], data_items['P_patch'][1]).numpy()
            positions = data_items['positions'].numpy()
            O_init = Generate_iObj(patterns, probe, positions)()
            data_items['O_init'] = torch.from_numpy(O_init)
            data_items['O_init'] = torch.stack([data_items['O_init'].real, data_items['O_init'].imag], axis=0)
            data_items['O_init'] = data_items['O_init'].to(torch.float32)
    
    # 打印物理参数信息
    if physics_params:
        print(f"Loaded physics parameters: {physics_params}")
    else:
        print("Warning: No physics parameters found in h5 file. Using simple FFT mode.")
    
    return data_items


def run_inference(config_path: str, checkpoint_path: str, output_dir: str):
    """
    运行推理
    
    Args:
        config_path: 配置文件路径
        checkpoint_path: 模型检查点路径
        output_dir: 输出目录
    """
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_seed(config.get('seed', 42))
    device = torch.device(config['device'])
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载模型
    print("Loading model...")
    unet = make_patch_unet(
        sample_size=config['patch_size'],
        cross_attention_dim=config.get('cond_dim', 768),
        base_ch=tuple(config.get('base_ch', (64, 128, 256, 256))),
        num_attention_heads=config.get('num_attention_heads', 8),
        attention_head_dim=config.get('attention_head_dim', None),
        attn_layers=config.get('attn_layers', 'last2'),
        use_pretrained=config.get('use_pretrained', False)
    ).to(device)
    
    cond_encoder = PatchCondEncoder(
        in_ch=2,
        cond_dim=config.get('cond_dim', 768),
        use_attention=config.get('use_cond_attention', True)
    ).to(device)
    
    # 加载权重
    checkpoint = load_checkpoint(checkpoint_path)
    load_state_dict_flexible(unet, checkpoint['unet'], strict=True)
    load_state_dict_flexible(cond_encoder, checkpoint['cond_encoder'], strict=True)
    
    unet.eval()
    cond_encoder.eval()
    
    # 加载测试数据
    print("Loading test data...")
    positions = config['data'].get('positions', 'all')
    if positions == 'all':
        positions = None
    elif isinstance(positions, int):
        positions = [positions]
    
    data_items = load_inference_data(config['data'], positions)
    print(f"Loaded test data with {len(data_items['I_patches'])} diffraction patterns")
    
    # 推理循环
    results = []
    total_time = 0
    O_gt = data_items['O_global'].unsqueeze(0).to(device)
    O_init = data_items['O_init'].unsqueeze(0).to(device)
    P_patch = data_items['P_patch'].unsqueeze(0).to(device)  # (1, 2, H, W)
    positions = data_items['positions'].to(device)
    
    I_patch = data_items['I_patches'].to(device)  # (N_scans, 1, H, W)
    
    # 创建物理传播器（如果有物理参数）
    propagator = None
    physics_params = data_items.get('physics_params', {})
    if physics_params:
        # 获取衍射图样的shape用于创建传播器
        diff_shape = (I_patch.shape[-2], I_patch.shape[-1])
        propagator = create_propagator_from_params(
            shape=diff_shape,
            energy=physics_params.get('energy'),
            distance=physics_params.get('distance'),
            psize=physics_params.get('psize'),
            resolution=physics_params.get('resolution'),
            device=str(device)
        )
        print(f"Created propagator: {propagator}")
    else:
        print("Using simple FFT mode (no physics parameters)")
    
    # 获取探测器掩模（如果存在）
    mask = data_items.get('mask')
    if mask is not None:
        mask = mask.to(device)

    # 记录开始时间
    start_time = torch.cuda.Event(enable_timing=True)
    end_time = torch.cuda.Event(enable_timing=True)
    start_time.record()
    
    # 执行采样
    save_intermediate = config.get('save_intermediate', False)
    intermediate_dir = os.path.join(output_dir, 'intermediate') if save_intermediate else None
    
    if config.get('use_adaptive', False):
        O_pred, stats = adaptive_sampling(unet, cond_encoder, config, P_patch, I_patch, O_init, positions, device)
    else:
        result = sample_one_patch(unet, cond_encoder, config, P_patch, I_patch, O_init, positions, device, 
                                 save_intermediate=save_intermediate, intermediate_dir=intermediate_dir,
                                 propagator=propagator, mask=mask)
        if save_intermediate:
            O_pred, intermediate_results = result
        else:
            O_pred = result
        stats = {}
    
    end_time.record()
    torch.cuda.synchronize()
    elapsed_time = start_time.elapsed_time(end_time) / 1000.0  # 转换为秒
    total_time += elapsed_time
    
    # 移回CPU
    O_pred = O_pred.detach().cpu()
    
    # 计算指标（如果有真值），并做形状对齐（双向中心裁剪到共同最小尺寸）
    metrics = {}
    if O_gt is not None:
        O_gt_cpu = O_gt.cpu()
        Hp, Wp = O_pred.shape[-2], O_pred.shape[-1]
        Hg, Wg = O_gt_cpu.shape[-2], O_gt_cpu.shape[-1]
        Hc, Wc = min(Hp, Hg), min(Wp, Wg)
        if (Hp != Hc) or (Wp != Wc):
            sh_p = (Hp - Hc) // 2
            sw_p = (Wp - Wc) // 2
            O_pred = O_pred[..., sh_p:sh_p+Hc, sw_p:sw_p+Wc]
        if (Hg != Hc) or (Wg != Wc):
            sh_g = (Hg - Hc) // 2
            sw_g = (Wg - Wc) // 2
            O_gt_cpu = O_gt_cpu[..., sh_g:sh_g+Hc, sw_g:sw_g+Wc]
        metrics = compute_patch_metrics(O_pred, O_gt_cpu)
    
    # 保存结果
    result = {
        'O_pred': O_pred.squeeze(0),  # (2, H, W)
        'metrics': metrics,
        'inference_time': elapsed_time,
        'stats': stats
    }
    results.append(result)
    
    # 保存单个结果
    output_file = os.path.join(output_dir, f'patch_{0:04d}.pt')
    torch.save(result, output_file)
    
    # 可视化（如果需要）
    if config.get('save_visualization', False):
        viz_path = os.path.join(output_dir, f'patch_{0:04d}_viz.png')
        # 使用对齐后的 O_gt_cpu（若已计算），否则用原始 O_gt；观测强度展示第一帧
        O_gt_for_viz = None
        if O_gt is not None:
            O_gt_for_viz = O_gt_cpu.squeeze(0) if 'O_gt_cpu' in locals() else O_gt.squeeze(0).cpu()
        I_for_viz = I_patch[0].cpu() if I_patch.dim() == 4 else I_patch.cpu()
        visualize_patch_result(
            O_pred.squeeze(0), O_gt_for_viz, I_for_viz,
            P_patch.squeeze(0).cpu(), save_path=viz_path
        )
    
    # 保存汇总结果
    summary = {
        'config': config,
        'total_patches': len(results),
        'total_time': total_time,
        'avg_time_per_patch': total_time / len(results),
        'results': results
    }
    
    summary_file = os.path.join(output_dir, 'inference_summary.pt')
    torch.save(summary, summary_file)
    
    # 计算整体统计
    if any(r['metrics'] for r in results):
        all_metrics = {}
        for key in results[0]['metrics'].keys():
            values = [r['metrics'][key] for r in results if r['metrics']]
            all_metrics[f'mean_{key}'] = np.mean(values)
            all_metrics[f'std_{key}'] = np.std(values)
        
        print("\n=== Inference Summary ===")
        print(f"Total patches: {len(results)}")
        print(f"Average time per patch: {total_time/len(results):.2f}s")
        print(f"Metrics:")
        for key, value in all_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # 保存CSV格式的指标
        import pandas as pd
        metrics_data = []
        for r in results:
            row = {'inference_time': r['inference_time']}
            row.update(r['metrics'])
            row.update(r['stats'])
            metrics_data.append(row)
        
        df = pd.DataFrame(metrics_data)
        csv_file = os.path.join(output_dir, 'metrics.csv')
        df.to_csv(csv_file, index=False)
        print(f"Metrics saved to: {csv_file}")
    
    print(f"Inference complete! Results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Ptychography Patch Inference")
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--positions", type=str, default="all", help="Positions to process (all, or comma-separated indices)")
    args = parser.parse_args()
    
    # 处理位置参数
    if args.positions != "all":
        try:
            positions = [int(p.strip()) for p in args.positions.split(',')]
            # 将位置信息写入临时配置
            with open(args.config, 'r') as f:
                config = yaml.safe_load(f)
            config['data']['positions'] = positions
            
            temp_config = args.config.replace('.yaml', '_temp.yaml')
            with open(temp_config, 'w') as f:
                yaml.dump(config, f)
            
            run_inference(temp_config, args.checkpoint, args.output)
            os.remove(temp_config)
        except:
            print("Invalid positions format. Use comma-separated indices or 'all'")
            return
    else:
        run_inference(args.config, args.checkpoint, args.output)


if __name__ == "__main__":
    main()