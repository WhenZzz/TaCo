<p align="center">
  <img src="assets/logo.png" alt="TaCo logo" width="280" />
</p>

<h1 align="center">TaCo</h1>

<h2 align="center">Selective Evidence Transfer over Target-Confuser Relations<br>for Limited-Modality Segmentation</h2>

<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">
  <!-- Replace #paper with the arXiv abstract URL when available. -->
  <a href="#paper"><img src="https://img.shields.io/badge/arXiv-Coming_soon-b31b1b?style=flat-square" alt="arXiv: coming soon" /></a>
  <a href="https://github.com/WhenZzz/TaCo"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github" alt="Code on GitHub" /></a>
</p>

## Overview

TaCo learns from a privileged teacher during training and deploys a student using limited imaging modalities. Task-defined target–confuser supports determine **where** to transfer; teacher correctness, confidence, and directed evidence advantage determine **whether** to transfer. A contextual residual and structural regularization complement selective evidence alignment.

![TaCo overview](assets/overview.png)

This repository contains the main method and its accompanying nnU-Net runtime. Pretrained weights and datasets are not distributed.

## Qualitative results

![Segmentation comparisons on BraTS2018, BraTS2020 and MyoPS++](assets/qualitative_results.png)

Representative segmentation results on BraTS2018, BraTS2020 and MyoPS++, comparing TaCo with other methods and ground-truth annotations (GT).

## Installation

Use Python 3.10 or newer. Install a CUDA-compatible PyTorch build for your machine, then run from this directory:

```bash
pip install -e .
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

Use the bundled runtime: the TaCo trainer follows its network-construction interface. Dependency requirements are in `pyproject.toml`; these ranges are not a frozen record of the original training environment.

## Data preparation

Obtain BraTS2018, BraTS2020, or MyoPS++ from their respective providers under their data-use terms. Arrange each dataset in nnU-Net format:

```text
DatasetXXX_Name/
├── dataset.json
├── imagesTr/      # CASE_0000.nii.gz, CASE_0001.nii.gz, ...
└── labelsTr/      # CASE.nii.gz
```

See the [nnU-Net dataset format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) for the file convention. Channel indices must agree with `dataset.json`.

| Dataset | Student inputs | Label configuration |
|---|---|---|
| BraTS2018 / BraTS2020 | T1, T2, FLAIR | Region heads in WT, TC, ET order; names `whole tumor`, `tumor core`, `enhancing tumor` |
| MyoPS++ | C0 | Exclusive integer labels including `myocardium` (or `myo`) and `scar` (or `lesion`) |

Configure the teacher with the privileged inputs and the same output-label convention as the student. Training requires the available teacher and student channels. Set channel indices explicitly rather than relying on dataset-specific ordering.

```bash
DATASET_ID=503  # replace with your local dataset ID
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" --verify_dataset_integrity
```

Use your intended training/validation split. Local dataset IDs and default cross-validation splits do not by themselves reproduce the paper's evaluation split.

## Training

### 1. Train the teacher

For a dataset containing exactly the teacher's input channels, train the standard nnU-Net teacher:

```bash
nnUNetv2_train "$DATASET_ID" 3d_fullres 0 -tr nnUNetTrainer
```

If the teacher uses a subset of the training dataset's channels, prepare a corresponding teacher dataset and compatible plans. Its architecture, channel count and output heads must match the model loaded by TaCo.

### 2. Train TaCo

Specify the channel indices in the student training dataset and the teacher checkpoint you trained:

```bash
# Example: a two-channel cardiac dataset ordered C0, LGE
export TACO_STUDENT_CHANNELS=0
export TACO_TEACHER_CHANNELS=0,1
export TACO_TEACHER_CHECKPOINT=/path/to/teacher/checkpoint_best.pth
nnUNetv2_train "$DATASET_ID" 3d_fullres 0 -tr nnUNetTrainerTaCo
```

For BraTS, set the student indices to T1/T2/FLAIR and the teacher indices to all four modalities according to your channel order. Keep the same channel settings when resuming and evaluating a model.

Defaults: confidence threshold 0.60, evidence margin 0.05, residual scale 0.50, alignment weight 0.25, hierarchy and volume regularization weights 0.05. The TaCo trainer uses 1,000 epochs for BraTS and 200 for cardiac data.

**Relation configuration.** `taco_config.py` defines four nested-region relations for BraTS. The supplied cardiac implementation defines myocardium–background, scar–myocardium and scar–background. This is a three-relation implementation; the submitted manuscript describes the two scar relations. The source is preserved here, and this configuration distinction should be checked when reproducing manuscript results.

## Inference and evaluation

```bash
nnUNetv2_predict -i /path/to/imagesTs -o /path/to/predictions \
  -d "$DATASET_ID" -c 3d_fullres -f 0 -tr nnUNetTrainerTaCo \
  -chk checkpoint_best.pth
```

The teacher is loaded only for training. The student network uses the configured limited channels. The bundled file-based predictor still follows the training dataset's input-file convention; a reduced-channel raw-data deployment pipeline must preserve the trained preprocessing and channel mapping. Do not assume that simply deleting input files is supported by this command.

For metric evaluation, use `nnUNetv2_evaluate_folder --help` and provide the dataset metadata, plans, reference labels and predictions. Use region-based evaluation for BraTS and class-based evaluation for cardiac data.

## Core code

All TaCo-specific code is in `nnunetv2/training/nnUNetTrainer/variants/taco/`:

- `nnUNetTrainerTaCo.py`: training, teacher loading and student construction.
- `taco_modules.py`: contextual residual, evidence transfer and structural losses.
- `taco_config.py`: task-specific labels and target–confuser relations.

## Acknowledgements and citation

Built on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet). The upstream Apache-2.0 license is retained in [LICENSE](LICENSE). The bundled runtime retains its upstream package metadata; the repository adds the TaCo implementation and usage documentation.

Please cite **TaCo: Selective Evidence Transfer over Target-Confuser Relations for Limited-Modality Segmentation (AAAI 2027)** and the nnU-Net paper when using this work. Full TaCo bibliographic details will be added with the proceedings record.

> Isensee et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 2021.

## Paper

Accepted at AAAI 2027. The arXiv link will be added here when available.
