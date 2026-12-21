# OCT IOI Detection

Code release for:

> **Quantitative Analysis of Vitreous Cells and Vitreoretinal Interface Irregularities in Optical Coherence Tomography for Brolucizumab-related Intraocular Inflammation Detection in Neovascular Age-related Macular Degeneration**
>
> Qianyi Deng, Yuhei Iga, Masahiro Akada, Junki Hoshino, Hidetaka Matsumoto, Hideo Akiyama, Kazumasa Kishimoto, Osamu Sugiyama, Akitaka Tsujikawa, Hiroshi Tamura, Masayuki Hata

Archived release: [doi:10.5281/zenodo.24083249](https://doi.org/10.5281/zenodo.24083249)

This repository contains the model and training code only. It runs on the
Ultralytics release listed in `requirements.txt`; `train.py` and `test.py`
register the channel purification module with Ultralytics before building or
loading a model.

No data, trained weights or per-patient results are distributed here. All
reported results, including the per-fold, class-wise, patient-level and
case-level tables, are in the Multimedia Appendices of the paper.

## Contents

| Path | Description |
| --- | --- |
| `cpm_module.py` | Channel purification module, adapted for detection from ADNet (Xu and Wang, *J Mar Sci Eng* 2024;12(6):852; see `NOTICE`). `CPM` is the softmax-gated form; `CPMSigmoid` is the sigmoid-gated form used by the proposed model. |
| `configs/yolo11_proposed.yaml` | Proposed model: stride-4 (P2) detection branch added, deepest (P5) stage removed, CPM after the P2 and P3 stages. |
| `configs/yolo11_no_cpm.yaml` | Same architecture with the CPM replaced by `nn.Identity`. Layer indices are identical, so the CPM is the only variable. |
| `configs/yolo11_reference.yaml` | Unmodified YOLO11n reference model. |
| `configs/dataset.yaml` | Dataset configuration template. |
| `configs/dataset_final.yaml` | Dataset configuration for the final model, with all development B-scans as the training set. |
| `train.py` | Patient-level 10-fold cross-validation loop, followed by a single run on all development patients that produces the final model. |
| `test.py` | Inference on the external cohort with the final model: per-visit vitreous cell and interface irregularity scores, their change from baseline to the post-injection visit, and the decision rule. Before scoring, it checks that each patient has exactly one horizontal and one vertical B-scan at each visit. |
| `binary.py` | Conventional image-processing baseline reported in the Multimedia Appendices: connected-component counts above an intensity threshold in a fixed band of the image covering the vitreous and the mean curvature of the inner retinal boundary, with the threshold and minimum object size selected on the development B-scans. |

## Usage

```
python train.py
python test.py
```

`train.py` saves the cross-validation runs in `runs/fold0` to `runs/fold9` and
the final model in `runs/final`. The final-epoch checkpoint of this run,
`runs/final/weights/last.pt`, is the file loaded by `test.py`. Before training,
set `path` in `configs/dataset_final.yaml` to the dataset folder. The final
model uses the B-scans of both folders, which together hold all development
B-scans:

```yaml
path: /path/to/datasets
train: [train/images, val/images]
val: [train/images, val/images]
```

`test.py` reads the external B-scans from `testset/images`. The files are named
`I-1H.png`, `I-1V.png`, `I-1HB.png` and `I-1VB.png`, where `I` or `N` marks a
patient with or without IOI, `H` or `V` the horizontal or vertical scan, and `B`
the baseline visit. If a B-scan is missing, duplicated or has an unrecognized
name, the script lists it and stops without computing any scores.

## Settings

| Item | Setting |
| --- | --- |
| Framework | Ultralytics 8.3.200 |
| Python / PyTorch / CUDA | 3.11.14 / 2.9.0 / 12.8 |
| Hardware | 3 x NVIDIA RTX A6000 (48 GB each) |
| Epochs | 500 |
| Input size | 1280 x 1280 |
| Batch size | 24 (8 per device) |
| Early stopping | Disabled (patience 0) |
| Mixed precision | Disabled |
| Optimizer | `auto`, resolves to AdamW |
| Learning rate / momentum | 0.001667 / 0.9 |
| Initialisation | Random, trained from scratch |
| Random seed | 42 |
| Deterministic operations | Enabled |
| Box loss | Complete IoU (framework default) |
| Augmentation | Framework defaults, applied after the patient-level split |

Inference uses a confidence threshold of 0.25 and a non-maximum-suppression
IoU threshold of 0.7 for counting, and a confidence threshold of 0.001 for
mAP.

## Licence

AGPL-3.0-only, following the Ultralytics source this work modifies. See
`LICENSE` and `NOTICE`.
