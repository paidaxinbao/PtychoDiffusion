# Patch-wise Ptychography × Diffusion

A patch-wise ptychography reconstruction system based on 🤗 Diffusers. This project implements a reconstruction pipeline that performs **patch-wise reconstruction (per scanning position/probe window) followed by global stitching/smooth fusion**. It utilizes a **Conditional Diffusion Prior (UNet2DConditionModel)** for complex-field sample patch reconstruction and incorporates **Physics-based Data Consistency (DC)** constraints during the sampling stage.

## 🎯 Key Features

- **Conditional Diffusion Model**: Uses `UNet2DConditionModel` to train conditional diffusion priors with support for Classifier-free guidance.
- **Physics-Constrained Sampling**: Integrates data consistency (DC) gradient steps based on physical propagation models into the DDIM sampling process.
- **Global Inference Support**: `infer_global.py` supports tiled prediction and fusion for large-scale samples.
- **Flexible Data Structure**: Native support for `.h5` formats and mixed dataset training across multiple probe types.
- **Complete Simulation Workflow**: Provides a comprehensive script to generate ptychography simulation data from natural images.

## 🏗️ Project Structure

- `src/train_global.py`: Core training script supporting Mixed Precision (AMP), EMA, and mixed dataset modes.
- `src/infer_global.py`: Core inference script supporting DDIM sampling, DC guidance, and tiled fusion prediction.
- `src/dataset_patch.py`: Efficient data loader supporting HDF5 format and multi-directory mixed loading.
- `src/models.py`: UNet model definitions and conditional encoders based on Diffusers.
- `src/forward.py`: Implementation of physical propagation models (`PtychoPropagator`) and Data Consistency algorithms.
- `scripts/gen_data.py`: Script for generating simulation data.
- `configs/`: Contains YAML configuration files for training and inference.

## 📦 Installation

```bash
pip install -r requirements.txt
```

Main dependencies:
- `torch >= 2.1`
- `diffusers >= 0.29.0`
- `accelerate`, `transformers`
- `h5py`, `numpy`, `scipy`, `matplotlib`

## 🚀 Usage Guide

### 1. Data Preparation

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

#### Simulation Data Generation
Use `scripts/gen_data.py` to generate data. **Note:** Before running, you must modify `obj_root_path` (path for natural images) and `probe_root_path` (path for probe data) in the script. The suggested probe naming convention is `probe_xx.npy`, where `xx` is the probe type name. The data generation code reads this field, but you may need to adjust the `p_name` variable in the loop within `gen_data.py`.

```bash
python scripts/gen_data.py
```

### 2. Model Training

First, modify the `data.root` path in `configs/global_train_mixed.yaml` to point to your data root directory. Then, execute the training:

```bash
python -m src.train_global --config configs/global_train_mixed.yaml
```

### 3. Reconstruction Inference

Perform inference using a trained checkpoint. You can adjust inference parameters (such as sampling steps, DC intensity, etc.) by modifying `configs/patch_infer.yaml`:

```bash
python -m src.infer_global \
    --config configs/patch_infer.yaml \
    --checkpoint experiments/checkpoint_best.pt \
    --output results/reconstruction
```

## 🛠️ Configuration Details

### Training Configuration (`global_train_mixed.yaml`)
- `use_mixed_dataset`: Set to `true` to support mixed training from multiple probe directories.
- `amp`: Whether to enable Automatic Mixed Precision training.
- `finetune_from` / `resume_from`: Supports fine-tuning or resuming from a checkpoint.

### Inference Configuration (`patch_infer.yaml`)
- `guidance.scale`: Classifier-free guidance scale.
- `dc.steps` / `dc.lr`: Number of iterations and step size for physical data consistency constraints.
- `tile.size` / `tile.overlap`: Patch size and overlap amount for global tiled inference.

## 📊 Evaluation and Visualization

- Training progress can be monitored via TensorBoard: `tensorboard --logdir ./runs`
- Inference results will be saved in the specified `--output` directory, including `.pt` result files and visualization images.

## 📄 License

MIT License

