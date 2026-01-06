# Patch-wise Ptychography × Diffusion

[English](#english) | [中文](#中文)

---

<a name="english"></a>
## English

A ptychography reconstruction system based on 🤗 Diffusers. This project implements a reconstruction pipeline that **reconstructs the entire scanned area directly, automatically calculating the field of view (FOV) and performing window-based (tiled) reconstruction for efficient processing**. It utilizes a **Conditional Diffusion Prior (UNet2DConditionModel)** for complex-field sample reconstruction and incorporates **Physics-based Data Consistency (DC)** constraints during the sampling stage.

### Key Features

- **Conditional Diffusion Model**: Uses `UNet2DConditionModel` to train conditional diffusion priors with support for Classifier-free guidance.
- **Physics-Constrained Sampling**: Integrates data consistency (DC) gradient steps based on physical propagation models into the DDIM sampling process.
- **Global Inference Support**: `infer_global.py` supports tiled prediction and fusion for large-scale samples.
- **Flexible Data Structure**: Native support for `.h5` formats and mixed dataset training across multiple probe types.
- **Complete Simulation Workflow**: Provides a comprehensive script to generate ptychography simulation data from natural images.

### Project Structure

- `src/train_global.py`: Core training script supporting Mixed Precision (AMP), EMA, and mixed dataset modes.
- `src/infer_global.py`: Core inference script supporting DDIM sampling, DC guidance, and tiled fusion prediction.
- `src/dataset_patch.py`: Efficient data loader supporting HDF5 format and multi-directory mixed loading.
- `src/models.py`: UNet model definitions and conditional encoders based on Diffusers.
- `src/forward.py`: Implementation of physical propagation models (`PtychoPropagator`) and Data Consistency algorithms.
- `scripts/gen_data.py`: Script for generating simulation data.
- `configs/`: Contains YAML configuration files for training and inference.

### Installation

```bash
pip install -r requirements.txt
```

Main dependencies:
- `torch >= 2.1`
- `diffusers >= 0.29.0`
- `accelerate`, `transformers`
- `h5py`, `numpy`, `scipy`, `matplotlib`

### Usage Guide

#### 1. Data Preparation

The project stores data in `.h5` format. The recommended directory structure is as follows:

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

You can download validation `.h5` files from [IHEPBox](https://ihepbox.ihep.ac.cn/ihepbox/index.php/s/pTc6H9obRtTFdqr).

#### Simulation Data Generation
Use `scripts/gen_data.py` to generate data. **Note:** Before running, you must modify `obj_root_path` (path for natural images) and `probe_root_path` (path for probe data) in the script. 
- You can set `obj_root_path` to the `./pic/` directory provided in this repository, which contains JPEG images that can be used to generate the `.h5` simulation files.
- The suggested probe naming convention is `probe_xx.npy`, where `xx` is the probe type name. The data generation code reads this field, but you may need to adjust the `p_name` variable in the loop within `gen_data.py`.

```bash
python scripts/gen_data.py
```

#### 2. Model Training

First, modify the `data.root` path in `configs/global_train_mixed.yaml` to point to your data root directory. Then, execute the training:

```bash
python -m src.train_global --config configs/global_train_mixed.yaml
```

#### 3. Reconstruction Inference

Perform inference using a trained checkpoint. You can adjust inference parameters (such as sampling steps, DC intensity, etc.) by modifying `configs/patch_infer.yaml`:

```bash
python -m src.infer_global \
    --config configs/patch_infer.yaml \
    --checkpoint experiments/checkpoint_best.pt \
    --output results/reconstruction
```

### Configuration Details

#### Training Configuration (`global_train_mixed.yaml`)
- `use_mixed_dataset`: Set to `true` to support mixed training from multiple probe directories.
- `amp`: Whether to enable Automatic Mixed Precision training.
- `finetune_from` / `resume_from`: Supports fine-tuning or resuming from a checkpoint.

#### Inference Configuration (`patch_infer.yaml`)
- `guidance.scale`: Classifier-free guidance scale.
- `dc.steps` / `dc.lr`: Number of iterations and step size for physical data consistency constraints.
- `tile.size` / `tile.overlap`: Patch size and overlap amount for global tiled inference.

### Evaluation and Visualization

- Training progress can be monitored via TensorBoard: `tensorboard --logdir ./runs`
- Inference results will be saved in the specified `--output` directory, including `.pt` result files and visualization images.

### License

MIT License

---

<a name="中文"></a>
## 中文

基于 🤗 Diffusers 的衍射层析成像重建系统。该项目实现了直接重建整个扫描区域的 ptychography 系统，它会**自动计算扫描视野（FOV）大小，并采用分窗口（Tiled）方式进行重建以提高效率**。系统使用**条件扩散先验（UNet2DConditionModel）**进行样品复域重建，并在采样阶段插入**物理数据一致性（Data Consistency, DC）**约束。

### 项目特点

- **条件扩散模型**：使用 UNet2DConditionModel 训练条件扩散先验，支持 Classifier-free guidance。
- **物理约束采样**：在 DDIM 采样过程中插入基于物理传播模型的数据一致性（DC）梯度步。
- **全局推理支持**：`infer_global.py` 支持在大尺度样品上进行滑窗（Tiled）预测与融合。
- **灵活的数据结构**：原生支持 `.h5` 格式，支持多探针类型的混合数据集训练。
- **完善的仿真流程**：提供从自然图像生成叠层成像仿真数据的完整脚本。

### 项目结构

- `src/train_global.py`: 核心训练脚本，支持混合精度训练（AMP）、EMA、混合数据集模式。
- `src/infer_global.py`: 核心推理脚本，支持 DDIM 采样、DC 引导、滑窗融合预测。
- `src/dataset_patch.py`: 高效的数据加载器，支持 HDF5 格式和多目录混合加载。
- `src/models.py`: 基于 Diffusers 的 UNet 模型定义与条件编码器。
- `src/forward.py`: 物理传播模型（PtychoPropagator）与数据一致性算法实现。
- `scripts/gen_data.py`: 数据仿真生成脚本。
- `configs/`: 包含训练和推理的 YAML 配置文件。

### 环境安装

```bash
pip install -r requirements.txt
```

主要依赖：
- `torch >= 2.1`
- `diffusers >= 0.29.0`
- `accelerate`, `transformers`
- `h5py`, `numpy`, `scipy`, `matplotlib`

### 使用指南

#### 1. 数据准备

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

验证用的 `.h5` 文件可以从 [IHEPBox](https://ihepbox.ihep.ac.cn/ihepbox/index.php/s/pTc6H9obRtTFdqr) 下载。

#### 仿真数据生成
使用 `scripts/gen_data.py` 生成数据。**注意：** 在运行前需要修改脚本中的 `obj_root_path`（存放自然图像的路径）和 `probe_root_path`（存放探针数据的路径）。
- 您可以将 `obj_root_path` 设置为本项目自带的 `./pic/` 目录，该目录下已存放了一些用于生成 h5 仿真数据的 JPEG 图片。
- probe 的命名方式建议为 `probe_xx.npy`，其中 `xx` 是 probe 的类型名称，生成数据的代码会读取这个字段，但你需要在 `gen_data.py` 中修改循环中的 `p_name` 变量。模拟的probe也可以在文件夹probe中找到例子。

```bash
python scripts/gen_data.py
```

#### 2. 模型训练

首先根据您的本地环境修改 `configs/global_train_mixed.yaml` 中的 `data.root` 路径，使其指向您的数据根目录。然后执行训练：

```bash
python -m src.train_global --config configs/global_train_mixed.yaml
```

#### 3. 重建推理

使用训练好的检查点进行推理。可以通过修改 `configs/patch_infer.yaml` 调整推理参数（如采样步数、DC 强度等）：

```bash
python -m src.infer_global \
    --config configs/patch_infer.yaml \
    --checkpoint experiments/checkpoint_best.pt \
    --output results/reconstruction
```

### 配置说明

#### 训练配置 (`global_train_mixed.yaml`)
- `use_mixed_dataset`: 设置为 `true` 以支持多探针目录混合训练。
- `amp`: 是否开启混合精度训练。
- `finetune_from` / `resume_from`: 支持微调或断点续训。

#### 推理配置 (`patch_infer.yaml`)
- `guidance.scale`: Classifier-free guidance 强度。
- `dc.steps` / `dc.lr`: 物理数据一致性约束的迭代步数和步长。
- `tile.size` / `tile.overlap`: 全局推理时的分块大小与重叠量。

### 评估与可视化

- 训练过程可以使用 TensorBoard 监控：`tensorboard --logdir ./runs`
- 推理结果将保存在指定的 `--output` 目录下，包含 `.pt` 结果文件和可视化图像。

### 许可证

MIT License
