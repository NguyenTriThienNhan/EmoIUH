# EmoIUH

This repository contains the source code for the facial expression recognition experiments in our paper.

---

## Table of Contents
Real-Time Facial Expression Recognition on Embedded Devices for Human–Robot Interaction: System Design and Evaluation

1. [System Requirements](#system-requirements)
2. [Environment Setup](#environment-setup)
3. [Dataset](#dataset)
4. [Usage Guide](#usage-guide)
   - [Quick Start](#quick-start)
   - [Individual Experiments](#individual-experiments)
   - [Custom Parameters](#custom-parameters)

---

## System Requirements
- **Python** 3.13 was used for the experiments.
- **Dependencies** are listed in [requirements.txt](requirements.txt).
- **Git** is required to download the POSTER V2 source code.

---

## Environment Setup

### 1. Clone the Repository
Open your terminal and run the following commands.
```bash
git clone https://github.com/NguyenTriThienNhan/EmoIUH.git
cd EmoIUH
```

### 2. Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows, run venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Dataset

The datasets used in our experiments are available from the following sources.

### Image Data (Experiments 1–5)
- **RAF-DB** — [Kaggle](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset)
- **FERPlus** — [FER2013 images](https://www.kaggle.com/datasets/deadskull7/fer2013) and [Microsoft FERPlus annotations](https://github.com/microsoft/FERPlus)

Extract RAF-DB under `data/` with the original `train/` and `test/` folders. Place `fer2013.csv` in `data/` and keep the original row order. The scripts download `fer2013new.csv` automatically if it is missing.

## Usage Guide

### Quick Start

Run all experiments with the default settings.
```bash
python main.py
```

This will execute all five experiments sequentially and save the results to the `results/` directory.

### Individual Experiments

#### 1. ResNet-18 Experiment (Convolutional Neural Network)
```bash
python experiments/resnet18_experiment.py
```

#### 2. ViT-B/16 Experiment (Vision Transformer)
```bash
python experiments/vit_b16_experiment.py
```

#### 3. APViT Experiment (Vision Transformer with Attentive Pooling)
```bash
python experiments/apvit_experiment.py
```

#### 4. POSTER V2 Experiment (Facial Landmark and Image Feature Fusion)
```bash
python experiments/poster_v2_experiment.py
```

#### 5. CLIP-LoRA Experiment (Low-Rank Adaptation of CLIP)
```bash
python experiments/clip_lora_experiment.py
```

### Custom Parameters

Select an experiment and specify the dataset and output directories.
```bash
python main.py --experiment apvit --data-dir ./data --output-dir ./results/run_02
```

Use `python main.py --help` to list the available options.

---
