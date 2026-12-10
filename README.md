
# PACE
## Patch-Adaptive Cross-Attention for Efficient Multimodal Sensor Fusion

PACE is a quality-aware multimodal sensor fusion framework designed to improve ground-vehicle detection using paired RGB and infrared (IR) imagery.

Traditional fusion approaches often apply cross-attention uniformly across both modalities, regardless of whether the information in each modality is reliable. PACE addresses this limitation through **patch-level, reliability-aware selective cross-attention**. It estimates the quality of each modality across spatial regions and selectively applies cross-attention only where combining RGB and IR information is expected to be beneficial.

The goal is to reduce unnecessary fusion computation while maintaining or improving detection performance, particularly under challenging sensing conditions.

## Authors

- **Tegan Hakim**
- **Gili Gordiyenko**

**University of Maryland, College Park**

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Dataset](#dataset)
- [Realistic Degraded Test Dataset](#realistic-degraded-test-dataset)
- [PACE Architecture](#pace-architecture)
- [Training Pipeline](#training-pipeline)
  - [1. Train Autoencoders](#1-train-autoencoders)
  - [2. Train Spatial Quality Estimators](#2-train-spatial-quality-estimators)
  - [3. Train the Reliability Gate](#3-train-the-reliability-gate)
  - [4. Selective Fusion and Detection](#4-selective-fusion-and-detection)
- [Evaluation](#evaluation)
- [Hardware and Deployment](#hardware-and-deployment)
- [Reproducibility and Documentation](#reproducibility-and-documentation)

---

## Overview

PACE introduces three main components:

1. **Spatial Quality Estimators:** Predict the reliability of RGB and IR imagery at the patch level.
2. **Reliability Gate:** Determines which spatial regions would benefit from cross-modal attention.
3. **Selective Fusion:** Applies pretrained cross-attention only to selected regions while retaining information from the more reliable modality elsewhere.

The resulting fused image is passed to a YOLO-based detection model for ground-vehicle detection.

PACE is evaluated against unconditional fusion approaches, including:

- **50/50 Image Addition:** Directly combines RGB and IR imagery.
- **CrossFuse:** Applies cross-attention throughout the image without selectively determining where fusion is necessary.
- **PACE:** Uses predicted modality quality and a learned reliability gate to determine where cross-attention should be applied.

---

## Repository Structure

The repository is organized into dedicated directories for the PACE implementation, baseline models, experimental development, evaluation, testing, and documentation.

```text
PACE/
├── baseline/
│   ├── Addition/
│   └── CrossFuse/
│
├── pace/
│
├── prototyping/
│   ├── encoder/
│   ├── quality_estimator/
│   ├── reliability_gate/
│   ├── selective_fusion/
│   └── synthetic_data_degradation/
│
├── evaluation/
├── reports/
├── tools/
├── tests/
├── requirements.txt
└── README.md
```

The major directories serve the following purposes:

- **`baseline/`**: Baseline implementations used for comparison, including CrossFuse and image addition.
- **`pace/`**: Organized interfaces for the complete PACE pipeline, including model components, data processing, training, and evaluation.
- **`prototyping/`**: Original component implementations, experimental model variations, and alternative training approaches retained to document the development process.
- **`evaluation/`**: Evaluation scripts, performance metrics, baseline comparisons, and visualization utilities.
- **`reports/`**: Research progress notes and project documentation.
- **`tools/`**: Utilities for experiment inventory and research artifact validation.
- **`tests/`**: Automated unit, integration, compatibility, and regression tests.

The repository preserves experimental implementations alongside the organized PACE pipeline to document the iterative development process and support future experimentation.

---

## Setup

Clone the repository:

```bash
git clone https://github.com/TeganHakim/PACE.git
cd PACE
```

Create and activate the Conda environment, then install the dependencies:

```bash
conda create -n pace python=3.12
conda activate pace
pip install -r requirements.txt
```

Note that the `requirements.txt` is aimed at Jetson hardware and may not be compatible with other systems. For Jetson or CUDA systems, install a PyTorch build compatible with the device's CUDA/JetPack environment before installing the remaining dependencies. The pinned requirements include CUDA-specific packages and are not a portable macOS environment.

---

## Dataset

For this research project, we engineered a custom dataset based on the [VisDrone-DroneVehicle](https://www.kaggle.com/datasets/brendanalvey/visdrone-dronevehicle/data?select=VisDrone-DroneVehicle) dataset from Kaggle.

The dataset contains paired RGB and IR imagery with corresponding vehicle annotations. The target detection classes are:

- Car
- Truck
- Bus
- Van
- Freight car

We developed a synthetic degradation pipeline to simulate challenging sensing conditions and generate spatial quality labels for training the quality estimators.

For detailed instructions on generating the original processed dataset, see [Dataset Generation Instructions for Reproducibility](prototyping/synthetic_data_degradation/README.md#dataset-generation-instructions-for-reproducibility).

### Synthetic Degradation

The synthetic degradation pipeline introduces controlled visual corruption into RGB and IR image pairs.

Degradation types include:

- **Sensor noise:** Simulates sensor interference and image corruption.
- **Localized blur:** Simulates obscured or degraded regions within an image.
- **Lighting degradation:** Simulates inadequate illumination in RGB imagery.

Each degradation is accompanied by a corresponding quality map that provides patch-level supervision for the spatial quality estimators.

The quality maps represent the reliability of each modality across an 8 × 8 spatial grid. These labels are used during training and are not directly required during inference.

---

## Realistic Degraded Test Dataset

To evaluate the robustness of PACE under localized sensor degradation, we generated an additional test dataset using the original VisDrone-DroneVehicle RGB/IR test images.

Each image pair contains one randomly selected degraded modality (RGB or IR), while the other modality remains free of synthetic degradation.

Two types of degradation are applied:

- **Sensor noise:** Severe noise introduced across 3–6 horizontal or vertical bands.
- **Localized blur:** Strong Gaussian blur applied to 3–6 irregular, droplet-shaped regions.

The degradation regions cover approximately 50% of the image and preferentially overlap annotated vehicles, allowing us to evaluate fusion performance when important visual information is corrupted.

All images are cropped to 640 × 512 pixels using the same preprocessing procedure as the original PACE dataset. The dataset also includes object annotations, binary degradation masks, and metadata describing the applied degradation.

This dataset is intended for evaluating the effectiveness of quality-aware selective fusion compared with unconditional fusion baselines, including 50/50 image addition.

**Download:** [Realistic Degraded Test Processed Dataset (Google Drive)](https://drive.google.com/file/d/1o3a4KJ8E6elQBhFz1uGteNtOOEI43QmX/view?usp=drive_link)

After downloading, extract the archive:

```bash
unzip realistic_degraded_test_processed_dataset.zip
```

The extracted dataset has the following structure:

```text
processed_dataset_realistic_degraded_v2/
├── test/
│   ├── rgb/
│   ├── ir/
│   ├── rgb_annotations/
│   ├── ir_annotations/
│   └── degradation_masks/
├── metadata.csv
└── realistic_degradation_config.json
```

---

## PACE Architecture

PACE consists of three primary stages: quality estimation, reliability-based routing, and selective fusion.

### 1. Spatial Quality Estimation

Separate spatial quality estimators predict the reliability of RGB and IR feature representations.

Each estimator receives features extracted by its corresponding pretrained encoder, along with degradation-related information, and produces an 8 × 8 quality map.

Each cell represents the estimated reliability of a spatial region, with values between 0 and 1:

- Values closer to 1 indicate higher estimated quality.
- Values closer to 0 indicate lower estimated quality.

The estimators are trained using the ground-truth quality maps generated during dataset preparation. At inference, quality is predicted directly from the input imagery through the pretrained encoder and quality estimator.

### 2. Reliability Gate

The reliability gate receives the predicted RGB and IR quality maps and determines where cross-attention should be activated.

It learns to identify regions where cross-modal fusion is expected to provide an improvement over using the more reliable modality alone.

The gate produces a spatial routing map:

- **Gate = 1:** Apply cross-attention to the selected region.
- **Gate = 0:** Bypass cross-attention and retain the higher-quality modality.

This allows PACE to avoid unnecessary fusion computation in regions where one modality already provides sufficiently reliable information.

### 3. Selective Fusion

PACE uses pretrained CrossFuse cross-attention and decoder components to fuse only the regions selected by the reliability gate.

For regions where cross-attention is not selected, PACE retains the corresponding region from the higher-quality modality.

For selected regions, the model extracts the necessary context, applies pretrained cross-attention and decoding, and replaces the corresponding region in the fused output.

The resulting fused image is passed to the YOLO11n detection model.

Unlike unconditional fusion, PACE allocates cross-attention computation selectively based on the estimated reliability of the input modalities.

---

## Training Pipeline

The PACE training process consists of several stages. The pretrained CrossFuse components provide the foundation for quality estimation and selective fusion.

### 1. Train Autoencoders

The RGB and IR autoencoders are trained separately using the CrossFuse implementation.

Training and evaluation used NVIDIA Jetson AGX Thor hardware.

Run the following commands, each with different `type_flag` values in `baseline/CrossFuse/args_auto.py`, to train the RGB and IR autoencoders separately. Make sure to do so inside a tmux session to avoid interruptions during training.

```bash
cd baseline/CrossFuse
python3 train_autoencoder.py
```

The resulting pretrained encoder weights are used by subsequent stages of the PACE pipeline.

### 2. Train Spatial Quality Estimators

The RGB and IR spatial quality estimators are trained separately using their corresponding pretrained encoders.

The encoder weights remain frozen during quality estimator training. The estimators learn to predict the ground-truth patch-level quality maps generated during dataset preparation.

Training uses a weighted mean squared error objective to learn spatial quality predictions.

The resulting RGB and IR quality estimator checkpoints are used by the reliability gate and selective fusion pipeline.

See [quality estimator training notes](prototyping/quality_estimator/README.md) and `prototyping/quality_estimator/train.py` for the implemented workflow.

### 3. Train the Reliability Gate

The reliability gate is trained to predict whether cross-attention is beneficial for a given spatial region.

Training uses the predicted RGB and IR quality maps as input. Pseudo-labels are generated by comparing the quality of the original modalities against the quality of a fused representation.

The gate is trained using binary cross-entropy with logits. Positive examples are weighted to address class imbalance.

The trained gate is subsequently used to generate spatial routing decisions during inference.

### 4. Selective Fusion and Detection

During inference, the complete PACE pipeline operates as follows:

1. Receive paired RGB and IR images.
2. Extract modality-specific features using the pretrained encoders.
3. Predict spatial quality maps using the RGB and IR quality estimators.
4. Pass both quality maps through the reliability gate.
5. Retain the higher-quality modality in regions where cross-attention is unnecessary.
6. Apply pretrained CrossFuse cross-attention and decoding to selected regions.
7. Pass the resulting fused image to YOLO11n for vehicle detection.

The pretrained CrossFuse attention and decoder components are reused rather than training a separate fusion network.

---

## Evaluation

PACE is evaluated against two unconditional fusion baselines:

| Method | Description |
|---|---|
| 50/50 Addition | Direct pixel-level combination of RGB and IR imagery. |
| CrossFuse | Dense cross-attention applied throughout the image. |
| PACE | Quality-aware, patch-adaptive selective cross-attention. |

Evaluation considers both computational efficiency and fusion/detection effectiveness.

### Detection Performance

Detection performance is evaluated using:

- **mAP@50:** Measures object detection accuracy at an IoU threshold of 0.50.
- **Recall:** Measures the proportion of ground-truth objects successfully detected.

### Computational Efficiency

Computational performance is evaluated using:

- **End-to-end latency:** Total inference time for the fusion and detection pipeline.
- **Fusion latency:** Time spent performing the fusion operation.
- **Memory usage:** Memory required during inference.

### Fusion Quality

Fusion quality is evaluated using:

- **Edge Stability F1:** Measures the preservation of structural edge information from the source modalities.
- **QAB/F:** Measures the quality of information transfer from the source images into the fused image.

### Robustness Evaluation

The realistic degraded test dataset is used to evaluate how effectively PACE handles localized corruption in either modality.

This evaluation is particularly important for determining whether selective fusion can preserve useful information from an unaffected modality while selectively incorporating information from the degraded modality where appropriate.

---

## Hardware and Deployment

Development and hardware experimentation were conducted using an NVIDIA Jetson AGX Thor Developer Kit.

The project also includes environment guidance for running the pipeline on other supported systems.

Hardware-specific considerations include:

- PyTorch and CUDA compatibility.
- NVIDIA driver and CUDA runtime compatibility.
- Jetson-specific package installation.
- Memory and inference performance constraints.

**Important:** CUDA compatibility and end-to-end inference performance must be validated on the physical target device. A successful software installation alone does not establish successful hardware deployment.

See `evaluation/jetson_preflight.py` for a read-only environment check and [evaluation instructions](evaluation/README_EVALUATION.md) for the actual evaluation commands.

---

## Reproducibility and Documentation

- [Dataset generation and quality labels](prototyping/synthetic_data_degradation/README.md)
- [Quality estimator training](prototyping/quality_estimator/README.md)
- [Evaluation instructions](evaluation/README_EVALUATION.md)
- [Condition analysis](evaluation/READ_CONDITION_ANALYSIS.md)

Original research implementations are retained in `prototyping/`, with public imports and entry points under `pace/`. Existing evaluation results and comparison reports are retained for reproducibility; they may reflect different experimental configurations.

---

## Running Unit Tests

Unit tests are written using `pytest` and are located in the `tests/` directory.

To run the full unit test suite, execute the following command from the repository root:

```bash
python -m pytest -q tests/
```

The `-q` flag enables quiet output, providing a concise summary of the test results.

For more detailed output, run:

```bash
python -m pytest -v tests/
```

---

## Acknowledgments

This project builds upon the VisDrone-DroneVehicle dataset and the CrossFuse multimodal image fusion framework.

PACE was developed as a research project exploring computationally efficient, reliability-aware multimodal sensor fusion for aerial ground-vehicle detection.