"""
工具函数模块

提供常用的工具函数，包括I/O、日志、随机种子设置等。
"""

import os
import random
import numpy as np
import torch
import yaml
import json
import time
from typing import Dict, Any, Optional
import logging
from pathlib import Path


def set_seed(seed: int):
    """
    设置随机种子以确保可重复性
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(log_dir: str, name: str = "train") -> logging.Logger:
    """
    设置日志记录
    
    Args:
        log_dir: 日志目录
        name: 日志名称
        
    Returns:
        配置好的logger
    """
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # 清除现有的handler
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # 文件handler
    log_file = os.path.join(log_dir, f"{name}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 格式化
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def save_checkpoint(state: Dict[str, Any], is_best: bool, checkpoint_dir: str):
    """
    保存模型检查点
    
    Args:
        state: 状态字典
        is_best: 是否是最佳模型
        checkpoint_dir: 检查点目录
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存最新模型
    latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pt')
    torch.save(state, latest_path)
    
    # 保存最佳模型
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'checkpoint_best.pt')
        torch.save(state, best_path)


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    加载模型检查点
    
    Args:
        checkpoint_path: 检查点路径
        
    Returns:
        状态字典
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # 显式指定 weights_only=False：我们的 checkpoint 包含 optimizer/lr_scheduler 等对象，不是纯权重文件
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    return checkpoint


def load_state_dict_flexible(model: torch.nn.Module,
                             state_dict: Dict[str, torch.Tensor],
                             strict: bool = True):
    """
    更健壮地加载 state_dict，自动处理是否带 'module.' 前缀（DDP/DataParallel）。

    典型场景：
    - checkpoint 来自 accelerate.get_state_dict(model)：通常不带 'module.'
    - 当前 model 是 torch.nn.parallel.DistributedDataParallel：其 keys 通常带 'module.'
    - 或者反过来：checkpoint 带 'module.'，但当前 model 没有
    """
    if state_dict is None:
        raise ValueError("state_dict is None")

    # 允许传入 OrderedDict / dict-like
    ckpt_keys = list(state_dict.keys())
    if len(ckpt_keys) == 0:
        # 空字典直接尝试加载（让 PyTorch 报错更明确）
        return model.load_state_dict(state_dict, strict=strict)

    model_keys = list(model.state_dict().keys())
    if len(model_keys) == 0:
        return model.load_state_dict(state_dict, strict=strict)

    ckpt_has_module = ckpt_keys[0].startswith("module.")
    model_has_module = model_keys[0].startswith("module.")

    # 将 ckpt 的 key 形态适配到 model
    if model_has_module and not ckpt_has_module:
        adapted = {f"module.{k}": v for k, v in state_dict.items()}
        return model.load_state_dict(adapted, strict=strict)
    elif (not model_has_module) and ckpt_has_module:
        adapted = {k[len("module."):]: v for k, v in state_dict.items()}
        return model.load_state_dict(adapted, strict=strict)
    else:
        return model.load_state_dict(state_dict, strict=strict)


def save_config(config: Dict[str, Any], save_path: str):
    """
    保存配置文件
    
    Args:
        config: 配置字典
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device(device_str: str = "auto") -> torch.device:
    """
    获取计算设备
    
    Args:
        device_str: 设备字符串 ("auto", "cpu", "cuda", "cuda:0", etc.)
        
    Returns:
        torch.device对象
    """
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    
    return device


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    计算模型参数数量
    
    Args:
        model: PyTorch模型
        
    Returns:
        参数统计字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def format_time(seconds: float) -> str:
    """
    格式化时间显示
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{int(minutes)}m {secs:.1f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {secs:.1f}s"


def format_size(size_bytes: int) -> str:
    """
    格式化文件大小显示
    
    Args:
        size_bytes: 字节数
        
    Returns:
        格式化的大小字符串
    """
    if size_bytes < 1024:
        return f"{size_bytes}B"
    elif size_bytes < 1024**2:
        return f"{size_bytes/1024:.1f}KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes/(1024**2):.1f}MB"
    else:
        return f"{size_bytes/(1024**3):.1f}GB"


class AverageMeter:
    """
    计算和存储平均值和当前值
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """重置所有统计"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        更新统计
        
        Args:
            val: 新值
            n: 样本数量
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Timer:
    """
    简单的计时器
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """重置计时器"""
        self.start_time = time.time()
    
    def elapsed(self) -> float:
        """
        获取经过的时间
        
        Returns:
            经过的秒数
        """
        return time.time() - self.start_time
    
    def lap(self) -> float:
        """
        获取间隔时间并重置
        
        Returns:
            间隔的秒数
        """
        elapsed = self.elapsed()
        self.reset()
        return elapsed


class ProgressTracker:
    """
    训练进度跟踪器
    """
    
    def __init__(self, total_epochs: int, steps_per_epoch: int):
        self.total_epochs = total_epochs
        self.steps_per_epoch = steps_per_epoch
        self.total_steps = total_epochs * steps_per_epoch
        self.current_epoch = 0
        self.current_step = 0
        self.start_time = time.time()
    
    def update(self, epoch: int, step: int):
        """更新进度"""
        self.current_epoch = epoch
        self.current_step = epoch * self.steps_per_epoch + step
    
    def get_progress(self) -> Dict[str, Any]:
        """获取进度信息"""
        elapsed = time.time() - self.start_time
        progress = self.current_step / self.total_steps
        
        if progress > 0:
            eta = elapsed / progress - elapsed
        else:
            eta = 0
        
        return {
            'epoch': self.current_epoch,
            'step': self.current_step,
            'total_steps': self.total_steps,
            'progress': progress,
            'elapsed': elapsed,
            'eta': eta,
            'elapsed_str': format_time(elapsed),
            'eta_str': format_time(eta)
        }


def create_exp_dir(base_dir: str, exp_name: Optional[str] = None) -> str:
    """
    创建实验目录
    
    Args:
        base_dir: 基础目录
        exp_name: 实验名称，如果None则使用时间戳
        
    Returns:
        实验目录路径
    """
    if exp_name is None:
        exp_name = time.strftime("%Y%m%d_%H%M%S")
    
    exp_dir = os.path.join(base_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 创建子目录
    subdirs = ['checkpoints', 'logs', 'configs', 'results']
    for subdir in subdirs:
        os.makedirs(os.path.join(exp_dir, subdir), exist_ok=True)
    
    return exp_dir


def backup_code(exp_dir: str, source_dirs: list = ['src']):
    """
    备份源代码到实验目录
    
    Args:
        exp_dir: 实验目录
        source_dirs: 要备份的源码目录列表
    """
    import shutil
    
    code_backup_dir = os.path.join(exp_dir, 'code_backup')
    os.makedirs(code_backup_dir, exist_ok=True)
    
    for src_dir in source_dirs:
        if os.path.exists(src_dir):
            dst_dir = os.path.join(code_backup_dir, src_dir)
            if os.path.exists(dst_dir):
                shutil.rmtree(dst_dir)
            shutil.copytree(src_dir, dst_dir)


def get_git_info() -> Dict[str, str]:
    """
    获取Git信息
    
    Returns:
        Git信息字典
    """
    import subprocess
    
    try:
        # 获取commit hash
        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        
        # 获取branch名称
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        
        # 检查是否有未提交的更改
        try:
            subprocess.check_output(
                ['git', 'diff-index', '--quiet', 'HEAD', '--'],
                stderr=subprocess.DEVNULL
            )
            dirty = False
        except subprocess.CalledProcessError:
            dirty = True
        
        return {
            'commit': commit_hash,
            'branch': branch,
            'dirty': dirty
        }
    except:
        return {
            'commit': 'unknown',
            'branch': 'unknown',
            'dirty': False
        }


def check_memory_usage():
    """
    检查GPU内存使用情况
    
    Returns:
        内存使用信息
    """
    if torch.cuda.is_available():
        current_device = torch.cuda.current_device()
        memory_allocated = torch.cuda.memory_allocated(current_device)
        memory_reserved = torch.cuda.memory_reserved(current_device)
        memory_total = torch.cuda.get_device_properties(current_device).total_memory
        
        return {
            'device': current_device,
            'allocated': memory_allocated,
            'reserved': memory_reserved,
            'total': memory_total,
            'allocated_gb': memory_allocated / (1024**3),
            'reserved_gb': memory_reserved / (1024**3),
            'total_gb': memory_total / (1024**3),
            'utilization': memory_reserved / memory_total
        }
    else:
        return None


def cleanup_checkpoints(checkpoint_dir: str, keep_last: int = 5, keep_best: bool = True):
    """
    清理旧的检查点文件
    
    Args:
        checkpoint_dir: 检查点目录
        keep_last: 保留最近的N个检查点
        keep_best: 是否保留最佳检查点
    """
    if not os.path.exists(checkpoint_dir):
        return
    
    # 获取所有检查点文件
    checkpoint_files = []
    for file in os.listdir(checkpoint_dir):
        if file.startswith('checkpoint_epoch_') and file.endswith('.pt'):
            epoch_num = int(file.split('_')[2].split('.')[0])
            checkpoint_files.append((epoch_num, file))
    
    # 按epoch排序
    checkpoint_files.sort()
    
    # 确定要删除的文件
    files_to_delete = []
    if len(checkpoint_files) > keep_last:
        files_to_delete = checkpoint_files[:-keep_last]
    
    # 删除文件（保留最佳检查点）
    for epoch_num, filename in files_to_delete:
        if keep_best and filename == 'checkpoint_best.pt':
            continue
        
        file_path = os.path.join(checkpoint_dir, filename)
        try:
            os.remove(file_path)
            print(f"Removed old checkpoint: {filename}")
        except OSError:
            pass