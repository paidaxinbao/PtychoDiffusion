import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize


def amp_phase(two_ch: torch.Tensor):
    """
    计算两通道复数的幅度和相位
    
    Args:
        two_ch: (B,2,H,W) 或 (...,2,H,W)
        
    Returns:
        amp: 幅度 (...,H,W)
        phase: 相位 (...,H,W)，范围 [0, 2π]
    """
    z = two_ch
    amp = torch.abs(z)
    phase = torch.angle(z)
    # 将 [-π, π] 转换为 [0, 2π]
    phase = (phase + 2 * np.pi) % (2 * np.pi)
    return amp, phase

def setup_matplotlib():
    """设置matplotlib参数"""
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.grid'] = False
    plt.rcParams['image.cmap'] = 'viridis'

def visualize_patch_result(O_pred: torch.Tensor, 
                          O_gt: torch.Tensor,
                          I_obs: torch.Tensor,
                          P_patch: torch.Tensor,
                          save_path: str,
                          title: str) -> plt.Figure:
    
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
    # 调整振幅对比度：使用5%到95%的范围屏蔽极端值并增强对比度
    pred_amp_vmin = np.percentile(pred_amp, 10)
    pred_amp_vmax = np.percentile(pred_amp, 90)
    im1 = axes[col_idx].imshow(pred_amp, cmap='viridis', vmin=pred_amp_vmin, vmax=pred_amp_vmax)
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
        
        # 调整真值振幅对比度：使用5%到95%的范围
        gt_amp_vmin = np.percentile(gt_amp, 10)
        gt_amp_vmax = np.percentile(gt_amp, 90)
        im3 = axes[col_idx].imshow(gt_amp, cmap='viridis', vmin=gt_amp_vmin, vmax=gt_amp_vmax)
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
        # 调整探针振幅对比度：使用5%到95%的范围
        P_amp_vmin = np.percentile(P_amp, 5)
        P_amp_vmax = np.percentile(P_amp, 95)
        im6 = axes[col_idx].imshow(P_amp, cmap='plasma', vmin=P_amp_vmin, vmax=P_amp_vmax)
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


def visualize_patch_research(O_pred: torch.Tensor,
                            O_gt: torch.Tensor,
                            I_obs: torch.Tensor,
                            P_patch: torch.Tensor,
                            save_path: str,
                            title: str = None) -> plt.Figure:
    """
    科研级可视化布局，更加紧凑且美观
    """
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from scipy.ndimage import gaussian_filter
    
    # 基础设置
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.size'] = 14
    
    # 计算幅度和相位
    pred_amp, pred_phase = amp_phase(O_pred.unsqueeze(0))
    pred_amp = pred_amp.squeeze().cpu().numpy()
    pred_phase = pred_phase.squeeze().cpu().numpy()
    
    # 平滑处理：使用高斯滤波
    sigma = 1.0
    pred_amp = gaussian_filter(pred_amp, sigma=sigma)
    pred_phase = gaussian_filter(pred_phase, sigma=sigma)
    
    # 创建画布 (宽度适配3列，高度适配2行)
    fig = plt.figure(figsize=(18, 9), facecolor='white')
    
    # 使用 GridSpec 进行精细控制
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.15, wspace=0.25)
    
    def add_subplot_with_colorbar(gs_pos, data, cmap, vmin=None, vmax=None):
        ax = fig.add_subplot(gs_pos)
        # 使用 bilinear 插值进行平滑显示
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear')
        ax.axis('off')
        
        # 精细控制 colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        cbar = plt.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=12)
        return ax

    # 进一步提升衬度：使用10%到90%的范围更剧烈地屏蔽极端值
    amp_vmin_perc, amp_vmax_perc = 10, 90

    # 以预测结果的振幅范围作为统一基准
    pred_amp_vmin = np.percentile(pred_amp, amp_vmin_perc)
    pred_amp_vmax = np.percentile(pred_amp, amp_vmax_perc)

    # 第一行：预测结果和观测强度
    # (0,0) Pred Amp
    add_subplot_with_colorbar(gs[0, 0], pred_amp, 'viridis', pred_amp_vmin, pred_amp_vmax)
    
    # (0,1) Pred Phase - 0 到 2π
    add_subplot_with_colorbar(gs[0, 1], pred_phase, 'viridis', 0, 2 * np.pi)
    
    # (0,2) Observed Intensity
    if I_obs is not None:
        I_np = I_obs.squeeze().cpu().numpy()
        I_np = gaussian_filter(I_np, sigma=sigma)
        add_subplot_with_colorbar(gs[0, 2], np.sqrt(I_np), 'hot')

    # 第二行：真值和探针
    if O_gt is not None:
        gt_amp, gt_phase = amp_phase(O_gt.unsqueeze(0))
        gt_amp = gt_amp.squeeze().cpu().numpy()
        gt_phase = gt_phase.squeeze().cpu().numpy()
        
        # 平滑处理真值
        gt_amp = gaussian_filter(gt_amp, sigma=sigma)
        gt_phase = gaussian_filter(gt_phase, sigma=sigma)
        
        # (1,0) GT Amp - 使用与预测结果完全一致的 colorbar 范围
        add_subplot_with_colorbar(gs[1, 0], gt_amp, 'viridis', pred_amp_vmin, pred_amp_vmax)
        
        # (1,1) GT Phase - 0 到 2π
        add_subplot_with_colorbar(gs[1, 1], gt_phase, 'viridis', 0, 2 * np.pi)

    # (1,2) Probe - 不限制数值范围，自动缩放以显示完整细节
    if P_patch is not None:
        P_amp, _ = amp_phase(P_patch.unsqueeze(0))
        P_amp = P_amp.squeeze().cpu().numpy()
        P_amp = gaussian_filter(P_amp, sigma=sigma)
        add_subplot_with_colorbar(gs[1, 2], P_amp, 'plasma', vmin=None, vmax=None)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

    return fig


data = torch.load(r"E:\PtychoDiffusion-1\results\paper_use\global_fcc_exp_data\patch_0000.pt")
print(data.keys())
object_pred = data['O_pred']
print("Predicted object shape:", object_pred.shape)
target = np.load(r"C:\Users\PXY\Desktop\target_object_4.npy")
print("Target object shape:", target.shape)

# 使用resize对齐尺寸
if object_pred.shape != target.shape:
    object_pred = resize(object_pred, target.shape)
print("Aligned predicted object shape:", object_pred.shape)

# 加载探针数据
probe = np.load(r"E:\MPT_v0.1\probe\probe_FCC_self_supervise_probe_init.npy")
print("Probe shape:", probe.shape)

# 转换为torch tensor并调整维度
O_pred = torch.from_numpy(object_pred).float()
O_gt = torch.from_numpy(target).float()
P_patch = torch.from_numpy(probe).float()
I_obs = torch.from_numpy(np.abs(np.fft.fftshift(np.fft.fft2(probe))) ** 2).float()

# 可视化结果 - 使用科研级布局
fig = visualize_patch_research(
    O_pred=O_pred,
    O_gt=O_gt,
    I_obs=I_obs,
    P_patch=P_patch,
    save_path="comparison_result_research_v2.png"
)

plt.show()