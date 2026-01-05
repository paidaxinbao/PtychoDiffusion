# Patch-wise Ptychography × Diffusion

基于 🤗 Diffusers 的补丁式衍射层析成像重建系统。该项目实现了"**按扫描位置/探针窗口逐块重建（patch-wise）→ 全局拼接/平滑融合**"的 ptychography 重建系统，使用**条件扩散先验（UNet2DConditionModel）**进行样品复域 patch 重建，并在采样阶段插入**物理数据一致性（Data Consistency, DC）**约束。

## 🎯 项目特点

- **条件扩散模型**：使用 UNet2DConditionModel 训练条件扩散先验，支持 Classifier-free guidance。
- **物理约束采样**：在 DDIM 采样过程中插入基于物理传播模型的数据一致性（DC）梯度步。
- **全局推理支持**：`infer_global.py` 支持在大尺度样品上进行滑窗（Tiled）预测与融合。
- **灵活的数据结构**：原生支持 `.h5` 格式，支持多探针类型的混合数据集训练。
- **完善的仿真流程**：提供从自然图像生成叠层成像仿真数据的完整脚本。

## 🏗️ 项目结构

- `src/train_global.py`: 核心训练脚本，支持混合精度训练（AMP）、EMA、混合数据集模式。
- `src/infer_global.py`: 核心推理脚本，支持 DDIM 采样、DC 引导、滑窗融合预测。
- `src/dataset_patch.py`: 高效的数据加载器，支持 HDF5 格式和多目录混合加载。
- `src/models.py`: 基于 Diffusers 的 UNet 模型定义与条件编码器。
- `src/forward.py`: 物理传播模型（PtychoPropagator）与数据一致性算法实现。
- `scripts/gen_data.py`: 数据仿真生成脚本。
- `configs/`: 包含训练和推理的 YAML 配置文件。

## 📦 环境安装

```bash
pip install -r requirements.txt
```

主要依赖：
- `torch >= 2.1`
- `diffusers >= 0.29.0`
- `accelerate`, `transformers`
- `h5py`, `numpy`, `scipy`, `matplotlib`

## 🚀 使用指南

### 1. 数据准备

项目使用 `.h5` 格式存储数据，推荐的目录结构如下：

```
data/
├── probe_type_A/
│   ├── train/
│   │   ├── experiment_0001.h5
│   │   └── ...
│   └── test/
│       ├── experiment_0001.h5
│       └── ...
├── probe_type_B/
│   └── ...
```

#### 仿真数据生成
使用 `scripts/gen_data.py` 生成数据。**注意：** 在运行前需要修改脚本中的 `obj_root_path`（存放自然图像的路径）和 `probe_root_path`（存放探针数据的路径）。probe的命名方式建议为`probe_xx.npy`其中xx是probe的类型名称，生成数据的代码会读取这个字段，但你需要在`gen_data.py`中修改循环中的p_name变量。

```bash
python scripts/gen_data.py
```

### 2. 模型训练

首先根据您的本地环境修改 `configs/global_train_mixed.yaml` 中的 `data.root` 路径，使其指向您的数据根目录。然后执行训练：

```bash
python -m src.train_global --config configs/global_train_mixed.yaml
```

### 3. 重建推理

使用训练好的检查点进行推理。可以通过修改 `configs/patch_infer.yaml` 调整推理参数（如采样步数、DC 强度等）：

```bash
python -m src.infer_global \
    --config configs/patch_infer.yaml \
    --checkpoint experiments/checkpoint_best.pt \
    --output results/reconstruction
```

## 🛠️ 配置说明

### 训练配置 (`global_train_mixed.yaml`)
- `use_mixed_dataset`: 设置为 `true` 以支持多探针目录混合训练。
- `amp`: 是否开启混合精度训练。
- `finetune_from` / `resume_from`: 支持微调或断点续训。

### 推理配置 (`patch_infer.yaml`)
- `guidance.scale`: Classifier-free guidance 强度。
- `dc.steps` / `dc.lr`: 物理数据一致性约束的迭代步数和步长。
- `tile.size` / `tile.overlap`: 全局推理时的分块大小与重叠量。

## 📊 评估与可视化

- 训练过程可以使用 TensorBoard 监控：`tensorboard --logdir ./runs`
- 推理结果将保存在指定的 `--output` 目录下，包含 `.pt` 结果文件和可视化图像。

## 📄 许可证

MIT License
