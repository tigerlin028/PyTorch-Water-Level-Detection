# Water Level Detection using SSD

A deep learning project for water level detection using Single Shot MultiBox Detector (SSD) models with PyTorch implementation.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Dataset Structure](#dataset-structure)
- [Data Splitting](#data-splitting)
- [Training](#training)
- [Models](#models)
- [Inference](#inference)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

## 🌊 Overview

This project implements water level detection using state-of-the-art object detection models. It supports multiple SSD architectures including VGG16-SSD and MobileNetV2-SSD-Lite for efficient water level monitoring in various environments.

## ✨ Features

- **Multiple Model Architectures**: VGG16-SSD and MobileNetV2-SSD-Lite
- **Custom Dataset Support**: VOC format annotation support
- **Automatic Image Conversion**: PNG to JPG conversion with XML annotation updates
- **Smart Data Splitting**: Random dataset splitting with configurable ratios
- **ONNX Export**: Model export for deployment and inference
- **TensorBoard Integration**: Training visualization and monitoring
- **Flexible Training**: Configurable hyperparameters and scheduling
- **Evaluation Tools**: Built-in evaluation scripts

## 🚀 Installation

### Prerequisites

- CUDA-compatible GPU (recommended)   
- Miniconda/Anaconda
- Install pytorch: https://pytorch.org/get-started/locally/
  Our actual environment: 5090, Python 3.11.9, CUDA 12.8, PyTorch 2.7.1 on Windows 11

### Environment Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd water_level
   ```

2. **Create conda environment:**
   ```bash
   conda env create -f environment.yml
   conda activate waterlevel_env
   ```

## 📁 Dataset Structure

The project uses VOC format for annotations. Your dataset should be organized as follows:

### Before Splitting
```
data/
└── VOC/
    ├── JPEGImages/         # Your images (.jpg, .png, etc.)
    ├── Annotations/        # XML annotation files
    ├── ImageSets/          # Split definition files (optional, will be created if missing)
    │   ├── Main/
    │   ├── Action/
    │   ├── Layout/
    │   └── Segmentation/
    └── labelmap.txt        # Class names (one per line)
```

**Image Format Support:**
- **JPG/JPEG files**: Used directly without conversion
- **PNG files**: Automatically converted to JPG format during splitting
- **Automatic XML updates**: Annotation files are updated to reference new JPG filenames
- **Quality preservation**: PNG conversion uses 95% JPEG quality to maintain image fidelity
### 📊 Data Splitting

Split your dataset into training and testing sets before training. The script automatically converts PNG images to JPG format and randomly splits your data with an 80:20 ratio by default:

```bash
conda activate waterlevel_env
python3 split_voc_data.py
```

**Preview the split before execution:**
```bash
python3 split_voc_data.py --dry-run
```

**Common options:**
- `--train-ratio 0.8` - Training set ratio (default: 80% train, 20% test)
- `--source data/VOC` - Source VOC directory (default)
- `--test-dir data/test/VOC` - Target test directory (default)
- `--seed 42` - Random seed for reproducible splits (default)
- `--dry-run` - Preview what would be done without moving files
- `--convert-png` - Convert PNG images to JPG format (default: enabled)
- `--no-convert-png` - Skip PNG to JPG conversion

**Custom split examples:**
```bash
# 90% training, 10% testing
python3 split_voc_data.py --train-ratio 0.9

# Custom directories
python3 split_voc_data.py --source data/VOC --test-dir data/validation/VOC

# Reproducible split with specific seed
python3 split_voc_data.py --seed 123

# Skip PNG conversion (if all images are already JPG)
python3 split_voc_data.py --no-convert-png

# Convert PNG files and use custom ratio
python3 split_voc_data.py --convert-png --train-ratio 0.8
```

### After Splitting
After running `split_voc_data.py`, your structure will be:

```
data/
├── VOC/                    # Training set (80% of data)
│   ├── JPEGImages/         # Training images (all in JPG format)
│   ├── Annotations/        # Training XML annotations (updated filenames)
│   ├── ImageSets/Main/     # Generated split files
│   │   └── train.txt       # Training split list
│   └── labelmap.txt          # Class names
└── test/
    └── VOC/                # Test set (20% of data)
        ├── JPEGImages/     # Test images (all in JPG format)
        ├── Annotations/    # Test XML annotations (updated filenames)
        ├── ImageSets/Main/
        │   └── test.txt    # Test split list
        └── labelmap.txt      # Class names (copy)
```

**Important Notes:**
- **Image Format**: All PNG images are automatically converted to JPG format
- **XML Updates**: Annotation files are updated to reference new JPG filenames
- **Pair Integrity**: The script ensures image-annotation pairs stay together
- **File Movement**: Images are **moved** (not copied) to avoid duplication
- **Safety Features**: The script asks for confirmation before making changes
- **Previ
### 📝 Labelmap.txt Format (Under VOC and test/VOC)

The `labelmap.txt` file should contain **one class name per line**, with no additional formatting:

```
class_name_1
class_name_2
class_name_3
...
```

**Example (current water level classes):**
```
background
full
not_full
foam_ready
```

**Important Notes:**
- **One class per line**: Each line contains exactly one class name
- **No extra spaces**: Avoid leading/trailing spaces (they're stripped automatically)
- **No commas or separators**: Unlike some formats, this uses newlines to separate classes
- **Case sensitive**: Class names should match exactly what's in your XML annotation files

**Processing Result:**
When loaded by the dataset, your `labelmap.txt` becomes:
- **Index 0**: `background`
- **Index 1**: `full`
- **Index 2**: `not_full` 
- **Index 3**: `foam_ready`

**Note for Jetson Deployment:** During training, a processed `labelmap.txt` file will be generated and saved in the `models/` directory. When deploying your trained model on Jetson devices, make sure to use this generated `labelmap.txt` file for inference instead of the original one.
ew Mode**: Use `--dry-run` to preview the split safely without changes

### 📊 Dataset Analysis

Analyze your VOC dataset for class distribution and imbalance issues:

```bash
conda activate waterlevel_env
python3 analyze_voc_balance.py
```

This script provides:
- **Class distribution analysis**: Count of instances and images per class
- **Imbalance detection**: Identifies if your dataset has class imbalance issues
- **Visualization**: Generates `voc_class_distribution.png` showing class distribution
- **Recommendations**: Suggests whether to use the `--balance-data` flag during training

**Example output:**
```
Classes: ['background', 'full', 'not_full']
Found 15364 annotation files

=== Class Distribution Analysis ===
Class           Instances    Images     Avg per Image  
-------------------------------------------------------
background      0            0          0.00           
full            2109         2109       1.00           
not_full        8465         8465       1.00           
-------------------------------------------------------
TOTAL           10574        15364     

=== Imbalance Analysis ===
Minimum instances per class: 2109
Maximum instances per class: 8465
Imbalance ratio (max/min): 4.01
⚠️  MODERATE IMBALANCE DETECTED! Consider using --balance-data flag.
```

**When to use balancing:**
- **Imbalance ratio > 10**: High imbalance - strongly recommended
- **Imbalance ratio > 5**: Moderate imbalance - recommended  
- **Imbalance ratio < 5**: Low imbalance - optional



## 🏋️ Training


### MobileNetV2-SSD-Lite Training

1. **Download pretrained weights:**
   
   Download from [Google Drive](https://drive.google.com/drive/folders/1pKn-RifvJGWiOx0ZCRLtCXM5GT5lAluu?usp=sharing) and place `mb2-ssd-lite-mp-0_686.pth` in the `models/` directory.

2. **Start training:**
   ```bash
   conda activate waterlevel_env
   python3 train_ssd.py \
     --datasets data/VOC \
     --validation-dataset data/test/VOC \
     --net mb2-ssd-lite \
     --pretrained-ssd models/mb2-ssd-lite-mp-0_686.pth \
     --batch-size 64 \
     --num-epochs 15 \
     --scheduler "multi-step" \
     --milestones "120,160"
   ```

   **For imbalanced datasets, add the `--balance-data` flag:**
   ```bash
   python3 train_ssd.py \
     --datasets data/VOC \
     --validation-dataset data/test/VOC \
     --net mb2-ssd-lite \
     --pretrained-ssd models/mb2-ssd-lite-mp-0_686.pth \
     --batch-size 64 \
     --num-epochs 15 \
     --scheduler "multi-step" \
     --milestones "120,160" \
     --balance-data
   ```
### VGG16-SSD Training

1. **Download pretrained weights:**
   ```bash
   wget -P models https://s3.amazonaws.com/amdegroot-models/vgg16_reducedfc.pth
   ```

2. **Start training:**
   ```bash
   conda activate waterlevel_env
   python3 train_ssd.py \
     --datasets data/VOC \
     --validation-dataset data/test/VOC \
     --net vgg16-ssd \
     --base-net models/vgg16_reducedfc.pth \
     --batch-size 64 \
     --num-epochs 20 \
     --scheduler "multi-step" \
     --milestones "120,160"
   ```

## 🤖 Models

### Available Architectures
- **MobileNetV2-SSD-Lite**: Optimized for mobile/edge deployment and supporting onnx
- VGG16-SSD: High accuracy, larger model size, it is not supporting the onnx version for now

### Model Export

Export trained models to ONNX format for deployment:

```bash
conda activate waterlevel_env
python3 scripts/onnx_export.py \
  --net mb2-ssd-lite \
  --input models/mb2-ssd-lite-best.pth \
  --labels models/labelmap.txt \
  --output models/mb2-ssd-lite-best.onnx
```

## 🔍 Inference

### PTH Model Inference

#### Image Inference
```bash
conda activate waterlevel_env
python3 scripts/pth_image_test.py \
  --model models/mb2-ssd-lite-best.pth \
  --label data/VOC/labelmap.txt \
  --image path/to/your-image.jpg \
  --net mb2-ssd-lite
```

#### Video Inference
```bash
conda activate waterlevel_env
python3 scripts/pth_video_test.py \
  --model models/mb2-ssd-lite-best.pth \
  --label data/VOC/labelmap.txt \
  --video path/to/your-video.mp4 \
  --net mb2-ssd-lite
```

### ONNX Model Inference

#### Image Inference
```bash
conda activate waterlevel_env
python3 scripts/onnx_image.py \
  --model models/mb2-ssd-lite-best.onnx \
  --label data/VOC/labelmap.txt \
  --image path/to/your-image.jpg
```

#### Simple Image Inference
```bash
conda activate waterlevel_env
python3 scripts/onnx_image.py \
  --model models/mb2-ssd-lite-best.onnx \
  --image path/to/your-image.jpg
```

#### Video Inference
```bash
conda activate waterlevel_env
python3 scripts/onnx_video.py \
  --model models/mb2-ssd-lite-best.onnx \
  --label data/VOC/labelmap.txt \
  --video path/to/your-video.mp4
```


## 🏗️ Project Structure

```
water_level/
├── data/                   # Dataset directory (gitignored)
├── models/                 # Model weights (gitignored)
├── scripts/               # Utility scripts
├── vision/                # Core vision modules
│   ├── datasets/          # Dataset handling
│   ├── nn/               # Neural network architectures
│   ├── ssd/              # SSD implementation
│   └── utils/            # Utility functions
├── train_ssd.py          # Training script
├── eval_ssd.py           # Evaluation script
├── split_voc_data.py     # Dataset splitting script
├── open_images_downloader.py  # Open Images dataset downloader
├── environment.yml       # Conda environment
└── README.md             # This file
```
