"""
可视化模块

提供用于可视化重建结果、训练过程等的函数。
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
import torch
from typing import Optional, List, Tuple, Dict, Any
import os

from .complex import amp_phase, to_complex


def setup_matplotlib():
    """设置matplotlib参数"""
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.grid'] = False
    plt.rcParams['image.cmap'] = 'viridis'


def visualize_patch_result(O_pred: torch.Tensor, 
                          O_gt: Optional[torch.Tensor] = None,
                          I_obs: Optional[torch.Tensor] = None,
                          P_patch: Optional[torch.Tensor] = None,
                          save_path: Optional[str] = None,
                          title: Optional[str] = None) -> plt.Figure:
    """
    可视化单个patch的重建结果
    
    Args:
        O_pred: 预测的样品复场 (2, H, W)
        O_gt: 真实样品复场 (2, H, W)，可选
        I_obs: 观测强度 (1, H, W)，可选
        P_patch: 探针复场 (2, H, W)，可选
        save_path: 保存路径
        title: 图标题
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    # 计算幅度和相位
    pred_amp, pred_phase = amp_phase(O_pred.unsqueeze(0))
    pred_amp = pred_amp.squeeze().cpu().numpy()
    pred_phase = pred_phase.squeeze().cpu().numpy()
    
    # 确定子图数量
    n_cols = 2  # 预测的幅度和相位
    if O_gt is not None:
        n_cols += 2  # 真值的幅度和相位
    if I_obs is not None:
        n_cols += 1  # 观测强度
    if P_patch is not None:
        n_cols += 1  # 探针幅度
    
    fig, axes = plt.subplots(1, n_cols, figsize=(4*n_cols, 4))
    if n_cols == 1:
        axes = [axes]
    
    col_idx = 0
    
    # 预测结果
    im1 = axes[col_idx].imshow(pred_amp, cmap='viridis')
    axes[col_idx].set_title('Predicted Amplitude')
    axes[col_idx].axis('off')
    plt.colorbar(im1, ax=axes[col_idx], fraction=0.046, pad=0.04)
    col_idx += 1
    
    im2 = axes[col_idx].imshow(pred_phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
    axes[col_idx].set_title('Predicted Phase')
    axes[col_idx].axis('off')
    plt.colorbar(im2, ax=axes[col_idx], fraction=0.046, pad=0.04)
    col_idx += 1
    
    # 真值（如果提供）
    if O_gt is not None:
        gt_amp, gt_phase = amp_phase(O_gt.unsqueeze(0))
        gt_amp = gt_amp.squeeze().cpu().numpy()
        gt_phase = gt_phase.squeeze().cpu().numpy()
        
        im3 = axes[col_idx].imshow(gt_amp, cmap='viridis')
        axes[col_idx].set_title('Ground Truth Amplitude')
        axes[col_idx].axis('off')
        plt.colorbar(im3, ax=axes[col_idx], fraction=0.046, pad=0.04)
        col_idx += 1
        
        im4 = axes[col_idx].imshow(gt_phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
        axes[col_idx].set_title('Ground Truth Phase')
        axes[col_idx].axis('off')
        plt.colorbar(im4, ax=axes[col_idx], fraction=0.046, pad=0.04)
        col_idx += 1
    
    # 观测强度
    if I_obs is not None:
        I_np = I_obs.squeeze().cpu().numpy()
        im5 = axes[col_idx].imshow(np.sqrt(I_np), cmap='hot')
        axes[col_idx].set_title('Observed Intensity (sqrt)')
        axes[col_idx].axis('off')
        plt.colorbar(im5, ax=axes[col_idx], fraction=0.046, pad=0.04)
        col_idx += 1
    
    # 探针
    if P_patch is not None:
        P_amp, _ = amp_phase(P_patch.unsqueeze(0))
        P_amp = P_amp.squeeze().cpu().numpy()
        im6 = axes[col_idx].imshow(P_amp, cmap='plasma')
        axes[col_idx].set_title('Probe Amplitude')
        axes[col_idx].axis('off')
        plt.colorbar(im6, ax=axes[col_idx], fraction=0.046, pad=0.04)
        col_idx += 1
    
    if title:
        fig.suptitle(title, fontsize=16)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig


def visualize_full_reconstruction(O_full: torch.Tensor,
                                O_gt: Optional[torch.Tensor] = None,
                                save_path: Optional[str] = None,
                                title: Optional[str] = None) -> plt.Figure:
    """
    可视化完整的重建结果
    
    Args:
        O_full: 完整重建结果 (2, H, W)
        O_gt: 真值 (2, H, W)，可选
        save_path: 保存路径
        title: 标题
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    # 计算幅度和相位
    full_amp, full_phase = amp_phase(O_full.unsqueeze(0))
    full_amp = full_amp.squeeze().cpu().numpy()
    full_phase = full_phase.squeeze().cpu().numpy()
    
    if O_gt is not None:
        n_rows, n_cols = 2, 3
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))
        
        # 预测结果
        im1 = axes[0, 0].imshow(full_amp, cmap='viridis')
        axes[0, 0].set_title('Reconstructed Amplitude')
        axes[0, 0].axis('off')
        plt.colorbar(im1, ax=axes[0, 0])
        
        im2 = axes[0, 1].imshow(full_phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
        axes[0, 1].set_title('Reconstructed Phase')
        axes[0, 1].axis('off')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # 真值
        gt_amp, gt_phase = amp_phase(O_gt.unsqueeze(0))
        gt_amp = gt_amp.squeeze().cpu().numpy()
        gt_phase = gt_phase.squeeze().cpu().numpy()
        
        im3 = axes[1, 0].imshow(gt_amp, cmap='viridis')
        axes[1, 0].set_title('Ground Truth Amplitude')
        axes[1, 0].axis('off')
        plt.colorbar(im3, ax=axes[1, 0])
        
        im4 = axes[1, 1].imshow(gt_phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
        axes[1, 1].set_title('Ground Truth Phase')
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1])
        
        # 误差图
        amp_error = np.abs(full_amp - gt_amp)
        phase_error = np.abs(np.remainder(full_phase - gt_phase + np.pi, 2*np.pi) - np.pi)
        
        im5 = axes[0, 2].imshow(amp_error, cmap='Reds')
        axes[0, 2].set_title('Amplitude Error')
        axes[0, 2].axis('off')
        plt.colorbar(im5, ax=axes[0, 2])
        
        im6 = axes[1, 2].imshow(phase_error, cmap='Reds')
        axes[1, 2].set_title('Phase Error')
        axes[1, 2].axis('off')
        plt.colorbar(im6, ax=axes[1, 2])
        
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        im1 = axes[0].imshow(full_amp, cmap='viridis')
        axes[0].set_title('Reconstructed Amplitude')
        axes[0].axis('off')
        plt.colorbar(im1, ax=axes[0])
        
        im2 = axes[1].imshow(full_phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
        axes[1].set_title('Reconstructed Phase')
        axes[1].axis('off')
        plt.colorbar(im2, ax=axes[1])
    
    if title:
        fig.suptitle(title, fontsize=16)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig


def plot_training_curves(metrics_history: Dict[str, List[Tuple[int, float]]],
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    绘制训练曲线
    
    Args:
        metrics_history: 指标历史，格式为 {metric_name: [(step, value), ...]}
        save_path: 保存路径
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    # 分离训练和验证指标
    train_metrics = {k: v for k, v in metrics_history.items() if k.startswith('train/')}
    val_metrics = {k: v for k, v in metrics_history.items() if k.startswith('val/')}
    
    # 确定子图数量
    unique_metrics = set()
    for key in metrics_history.keys():
        metric_name = key.split('/')[-1]  # 去除train/val前缀
        unique_metrics.add(metric_name)
    
    n_metrics = len(unique_metrics)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    metric_idx = 0
    for metric_name in sorted(unique_metrics):
        row = metric_idx // n_cols
        col = metric_idx % n_cols
        ax = axes[row, col]
        
        # 绘制训练曲线
        train_key = f'train/{metric_name}'
        if train_key in metrics_history:
            steps, values = zip(*metrics_history[train_key])
            ax.plot(steps, values, label=f'Train {metric_name}', alpha=0.7)
        
        # 绘制验证曲线
        val_key = f'val/{metric_name}'
        if val_key in metrics_history:
            steps, values = zip(*metrics_history[val_key])
            ax.plot(steps, values, label=f'Val {metric_name}', alpha=0.7)
        
        ax.set_xlabel('Step')
        ax.set_ylabel(metric_name)
        ax.set_title(f'{metric_name.capitalize()} Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        metric_idx += 1
    
    # 隐藏多余的子图
    for i in range(metric_idx, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig


def plot_frc_curve(frc_data: Dict[str, np.ndarray], 
                  save_path: Optional[str] = None) -> plt.Figure:
    """
    绘制傅里叶环相关曲线
    
    Args:
        frc_data: FRC数据，包含'frequency'和'frc'
        save_path: 保存路径
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    freqs = frc_data['frequency']
    frc_values = frc_data['frc']
    
    ax.plot(freqs, frc_values, 'b-', linewidth=2, label='FRC')
    ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='0.5 threshold')
    ax.axhline(y=0.143, color='orange', linestyle='--', alpha=0.7, label='1/7 threshold')
    
    # 找到分辨率点
    resolution_idx = np.where(frc_values < 0.5)[0]
    if len(resolution_idx) > 0:
        resolution_freq = freqs[resolution_idx[0]]
        ax.axvline(x=resolution_freq, color='g', linestyle=':', alpha=0.7, 
                  label=f'Resolution: {resolution_freq:.3f}')
    
    ax.set_xlabel('Normalized Frequency')
    ax.set_ylabel('Fourier Ring Correlation')
    ax.set_title('Fourier Ring Correlation')
    ax.set_xlim([0, freqs.max()])
    ax.set_ylim([0, 1])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig


def visualize_scan_pattern(positions: List[Tuple[float, float]], 
                          patch_size: int,
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    可视化扫描模式
    
    Args:
        positions: 扫描位置列表 [(x, y), ...]
        patch_size: patch尺寸（用于绘制覆盖区域）
        save_path: 保存路径
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    positions = np.array(positions)
    x_coords = positions[:, 0]
    y_coords = positions[:, 1]
    
    # 绘制扫描点
    scatter = ax.scatter(x_coords, y_coords, c=range(len(positions)), 
                        cmap='viridis', s=50, alpha=0.7)
    
    # 绘制patch覆盖区域（前几个点）
    for i, (x, y) in enumerate(positions[:min(10, len(positions))]):
        rect = Rectangle((x - patch_size/2, y - patch_size/2), 
                        patch_size, patch_size,
                        linewidth=1, edgecolor='red', facecolor='none', alpha=0.5)
        ax.add_patch(rect)
    
    # 绘制扫描路径
    ax.plot(x_coords, y_coords, 'k-', alpha=0.3, linewidth=1)
    
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title(f'Scan Pattern ({len(positions)} positions)')
    ax.set_aspect('equal', adjustable='box')
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Scan Order')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig


def create_animation_frames(reconstructions: List[torch.Tensor],
                           save_dir: str,
                           prefix: str = "frame") -> List[str]:
    """
    创建动画帧（用于制作重建过程动画）
    
    Args:
        reconstructions: 重建结果列表
        save_dir: 保存目录
        prefix: 文件名前缀
        
    Returns:
        生成的文件路径列表
    """
    setup_matplotlib()
    os.makedirs(save_dir, exist_ok=True)
    
    frame_paths = []
    
    for i, O_recon in enumerate(reconstructions):
        # 计算幅度
        amp, _ = amp_phase(O_recon.unsqueeze(0))
        amp = amp.squeeze().cpu().numpy()
        
        # 保存为图像
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        im = ax.imshow(amp, cmap='viridis')
        ax.set_title(f'Reconstruction Step {i+1}')
        ax.axis('off')
        plt.colorbar(im, ax=ax)
        
        frame_path = os.path.join(save_dir, f"{prefix}_{i:04d}.png")
        plt.savefig(frame_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        frame_paths.append(frame_path)
    
    return frame_paths


def plot_convergence_analysis(residuals: List[float],
                            metrics: List[Dict[str, float]],
                            save_path: Optional[str] = None) -> plt.Figure:
    """
    绘制收敛分析图
    
    Args:
        residuals: 残差列表
        metrics: 指标历史列表
        save_path: 保存路径
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    steps = range(len(residuals))
    
    # 残差曲线
    axes[0, 0].semilogy(steps, residuals, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Residual (log scale)')
    axes[0, 0].set_title('Convergence - Residual')
    axes[0, 0].grid(True, alpha=0.3)
    
    # RMSE曲线
    if metrics and 'rmse' in metrics[0]:
        rmse_values = [m['rmse'] for m in metrics]
        axes[0, 1].plot(steps[:len(rmse_values)], rmse_values, 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].set_title('Reconstruction Quality - RMSE')
        axes[0, 1].grid(True, alpha=0.3)
    
    # PSNR曲线
    if metrics and 'psnr' in metrics[0]:
        psnr_values = [m['psnr'] for m in metrics]
        axes[1, 0].plot(steps[:len(psnr_values)], psnr_values, 'g-', linewidth=2)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('PSNR (dB)')
        axes[1, 0].set_title('Reconstruction Quality - PSNR')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 多个指标对比
    if metrics:
        metric_names = ['rmse', 'psnr', 'ssim']
        for metric_name in metric_names:
            if metric_name in metrics[0]:
                values = [m[metric_name] for m in metrics]
                # 归一化到[0,1]
                values = np.array(values)
                if metric_name == 'rmse':
                    values = 1 - (values - values.min()) / (values.max() - values.min() + 1e-8)
                else:
                    values = (values - values.min()) / (values.max() - values.min() + 1e-8)
                
                axes[1, 1].plot(steps[:len(values)], values, label=metric_name.upper(), linewidth=2)
        
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Normalized Metric')
        axes[1, 1].set_title('Metrics Comparison')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig


def visualize_ddim_sampling_process(intermediate_results: Dict[str, List[Tuple[int, torch.Tensor]]],
                                   save_path: Optional[str] = None,
                                   title: Optional[str] = None) -> plt.Figure:
    """
    可视化DDIM采样过程中的中间结果
    
    绘制两个子图：一个显示振幅，一个显示相位
    每个子图包含2行（guidance后和DC后）× n列（时间步）
    
    Args:
        intermediate_results: 中间结果字典，包含:
            - 'after_guidance': [(step, tensor), ...] classifier_free_guidance后的结果
            - 'after_dc': [(step, tensor), ...] dc_inner_loop后的结果
        save_path: 保存路径
        title: 图标题
        
    Returns:
        Figure对象
    """
    setup_matplotlib()
    
    # 获取两种结果
    after_guidance = intermediate_results.get('after_guidance', [])
    after_dc = intermediate_results.get('after_dc', [])
    
    # 确定显示的时间步数量
    n_steps = max(len(after_guidance), len(after_dc))
    
    if n_steps == 0:
        raise ValueError("No intermediate results to visualize")
    
    print(f"Visualizing {n_steps} time steps")
    print(f"After guidance steps: {[step for step, _ in after_guidance]}")
    print(f"After DC steps: {[step for step, _ in after_dc]}")
    
    # 创建两个子图：上面是振幅，下面是相位
    # 每个子图是2行（guidance和DC）× n_steps列（时间步）
    fig = plt.figure(figsize=(4*n_steps, 12))
    
    # 创建GridSpec用于更好的布局控制
    import matplotlib.gridspec as gridspec
    gs = gridspec.GridSpec(4, n_steps + 1, figure=fig, 
                          height_ratios=[1, 1, 1, 1],
                          width_ratios=[1]*n_steps + [0.05],
                          hspace=0.3, wspace=0.1)
    
    # 振幅图：第0-1行
    amp_axes = []
    for row in range(2):
        row_axes = []
        for col in range(n_steps):
            ax = fig.add_subplot(gs[row, col])
            row_axes.append(ax)
        amp_axes.append(row_axes)
    
    # 相位图：第2-3行
    phase_axes = []
    for row in range(2):
        row_axes = []
        for col in range(n_steps):
            ax = fig.add_subplot(gs[row + 2, col])
            row_axes.append(ax)
        phase_axes.append(row_axes)
    
    # 绘制振幅图 - 第一行：after_guidance
    amp_images_guidance = []
    for col_idx, (step, x_tensor) in enumerate(after_guidance):
        # 计算幅度和相位
        amp, phase = amp_phase(x_tensor.unsqueeze(0) if x_tensor.dim() == 3 else x_tensor)
        amp = amp.squeeze().cpu().numpy()
        
        im = amp_axes[0][col_idx].imshow(amp, cmap='viridis')
        amp_axes[0][col_idx].set_title(f'Step {step}', fontsize=10)
        amp_axes[0][col_idx].axis('off')
        amp_images_guidance.append(im)
    
    # 绘制振幅图 - 第二行：after_dc
    amp_images_dc = []
    for col_idx, (step, x_tensor) in enumerate(after_dc):
        amp, phase = amp_phase(x_tensor.unsqueeze(0) if x_tensor.dim() == 3 else x_tensor)
        amp = amp.squeeze().cpu().numpy()
        
        im = amp_axes[1][col_idx].imshow(amp, cmap='viridis')
        amp_axes[1][col_idx].axis('off')
        amp_images_dc.append(im)
    
    # 绘制相位图 - 第一行：after_guidance
    phase_images_guidance = []
    for col_idx, (step, x_tensor) in enumerate(after_guidance):
        amp, phase = amp_phase(x_tensor.unsqueeze(0) if x_tensor.dim() == 3 else x_tensor)
        phase = phase.squeeze().cpu().numpy()
        
        im = phase_axes[0][col_idx].imshow(phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
        phase_axes[0][col_idx].set_title(f'Step {step}', fontsize=10)
        phase_axes[0][col_idx].axis('off')
        phase_images_guidance.append(im)
    
    # 绘制相位图 - 第二行：after_dc
    phase_images_dc = []
    for col_idx, (step, x_tensor) in enumerate(after_dc):
        amp, phase = amp_phase(x_tensor.unsqueeze(0) if x_tensor.dim() == 3 else x_tensor)
        phase = phase.squeeze().cpu().numpy()
        
        im = phase_axes[1][col_idx].imshow(phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
        phase_axes[1][col_idx].axis('off')
        phase_images_dc.append(im)
    
    # 添加行标签
    amp_axes[0][0].set_ylabel('Amplitude\nAfter Guidance', fontsize=10, rotation=0, labelpad=50, va='center')
    amp_axes[1][0].set_ylabel('Amplitude\nAfter DC', fontsize=10, rotation=0, labelpad=50, va='center')
    phase_axes[0][0].set_ylabel('Phase\nAfter Guidance', fontsize=10, rotation=0, labelpad=50, va='center')
    phase_axes[1][0].set_ylabel('Phase\nAfter DC', fontsize=10, rotation=0, labelpad=50, va='center')
    
    # 添加共用colorbar - 振幅（第0-1行最右侧）
    if amp_images_guidance:
        cbar_ax_amp = fig.add_subplot(gs[0:2, n_steps])
        fig.colorbar(amp_images_guidance[0], cax=cbar_ax_amp, label='Amplitude')
    
    # 添加共用colorbar - 相位（第2-3行最右侧）
    if phase_images_guidance:
        cbar_ax_phase = fig.add_subplot(gs[2:4, n_steps])
        fig.colorbar(phase_images_guidance[0], cax=cbar_ax_phase, label='Phase (rad)')
    
    if title:
        fig.suptitle(title, fontsize=16, y=0.99)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    return fig