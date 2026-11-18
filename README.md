# **FENIX AI: Frame-persistent Early-warning with Noise-Immune XAI**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6%2Bcu124-ee4c2c.svg)](https://pytorch.org/)
[![CUDA Acceleration](https://img.shields.io/badge/CUDA-RTX%203050%20(6GB)-green.svg)](https://developer.nvidia.com/cuda-zone)
[![Phase I Status](https://img.shields.io/badge/Phase%20I-Verified%20Complete-brightgreen.svg)](Phase_I/results/comparison.md)
[![Proprietary Project](https://img.shields.io/badge/License-Proprietary-red.svg)](#9-intellectual-property--copyright)

### **Deep Learning PBL**

* **Student Name:** Sajal Kapoor  
* **SAP ID:** 590011842  
* **Batch:** B. Tech CSE AIML B2 (3rd Year)  
* **Institution:** UPES, Dehradun  

---

## 1. Project Purpose & Problem Statement

Wildfires cause severe ecological, economic, and atmospheric damage when detection is delayed. Early warning camera systems installed on remote lookout towers frequently suffer from high false alarm rates (FAR) triggered by non-fire environmental phenomena (mountain fog, low clouds, dust plumes, dusk lighting).

**FENIX AI** is an end-to-end deep learning vision system engineered for early smoke plume and ignition detection in wilderness surveillance imagery.

Phase I establishes:

1. **Data Integrity & Leak-Free Partitioning:** Elimination of severe video-burst near-duplicate leakage in the D-Fire dataset via 64-bit perceptual hash (pHash) graph clustering.
2. **Multi-Label Hazard Formulation:** Multi-label classification ($\mathbf{y} \in \{0, 1\}^2$) handling co-occurring smoke and flame alongside hard-negative non-fire scenes.
3. **Comparative Architectural Benchmark:** Systematic 3-arm evaluation comparing unconstrained transfer learning, selective layer freezing, and training from scratch across multiple seeds.

---

## 2. Multi-Label Classification Formulation

Unlike single-label models that collapse multi-hazard scenes, FENIX AI evaluates independent binary detection channels:
$$\mathbf{y} \in \{0, 1\}^2 \\ \text{where} \quad y_0 = \text{smoke}, \quad y_1 = \text{fire}$$

- **Target Encoding:**
  - Negative scene (fog, trees, mountains): `[0, 0]` (45.70% of dataset, 9,838 images)
  - Smoke only: `[1, 0]` (27.25% of dataset, 5,867 images)
  - Fire only: `[0, 1]` (5.41% of dataset, 1,164 images)
  - Both smoke & fire: `[1, 1]` (21.64% of dataset, 4,658 images)
- **Loss Function:** Binary Cross-Entropy with Logits (`nn.BCEWithLogitsLoss`) utilizing positive class weights derived strictly from the training split:
  $$\text{pos\_weight} = [\text{smoke}: 1.0453, \; \text{fire}: 2.6963]$$

---

## 3. Leak-Free Perceptual Hash Partitioning

An audit of the raw D-Fire distribution revealed that **27.52% of test images** shared identical 64-bit perceptual hashes (`pHash`) with training images due to consecutive surveillance burst slicing (`AoF` prefix).

FENIX AI resolved this through exact graph clustering:

1. All 21,527 images were pooled and hashed using 64-bit Discrete Cosine Transform pHash.
2. Pairwise Hamming distances were evaluated ($d \le 4$) using vectorized popcount and Disjoint Set Union (Union-Find) clustering, creating **12,205 disjoint clusters**.
3. Clusters were allocated as atomic units (70% Train, 15% Val, 15% Test) with category stratification:
   - **Train:** 15,070 images (70.01%), 8,543 clusters
   - **Validation:** 3,229 images (15.00%), 1,831 clusters
   - **Test:** 3,228 images (14.99%), 1,831 clusters
4. **Verification:** Cross-split hash and near-duplicate leakage at $d \le 4$ is **0.00%** across all split pairs.

---

## 4. Architectural Suite: 3-Arm Comparative Study

```text
[Input Camera Frame: 224x224 RGB]
                 │
                 ├──► [Reference Baseline (Recommended Deployable Model)]
                 │    • Standard torchvision ResNet-18 (ImageNet-1K pretrained)
                 │    • All parameters actively fine-tuned with differential LR
                 │    • Lowest false alarm rate (FAR = 6.14% ± 2.02%; 8.58% ± 0.46% at tau_85)
                 │
                 ├──► [Adapted Model (Selective Layer Freezing)]
                 │    • Frozen early trunk (conv1 -> layer3 in permanent eval mode)
                 │    • Trainable high-level stage (layer4)
                 │    • Custom Head: Dropout(0.3) -> Linear(512->128) -> ReLU -> Dropout(0.2) -> Linear(128->2)
                 │    • Higher FAR (15.36% ± 7.75%; 11.65% ± 3.08% at tau_85) due to constrained early filter adaptation
                 │
                 └──► [Scratch Custom CNN]
                      • 4-stage Conv-BN-ReLU-MaxPool
                      • Random Kaiming normal initialization (no pretraining)
                      • Demonstrates +6.15 pp F1 gain and 21.64 pp FAR reduction from transfer learning
```

---

## 5. Repository Structure

```text
FENIX-AI/
├── .gitignore
├── README.md
└── Phase_I/
    ├── configs/
    │   └── base.yaml                   # Central configuration store
    ├── logs/
    │   ├── aiLog.csv                   # GenAI Usage Logs
    │   └── citeLog.csv                 # Academic bibliography
    ├── proposal/
    │   └── Proposal.md                 # Phase I project proposal
    ├── results/
    │   ├── curves/                     # Multi-seed per-epoch CSV loss & F1 curves (seeds 42-44)
    │   ├── architecture_PYROS_Adapted_ResNet18.png # Layer diagram of adapted model
    │   ├── audit_summary.json          # Dataset audit counts, class breakdown & SHA-256 digests
    │   ├── benchmark_summary.json      # Official 3-seed benchmark results & bootstrap CIs
    │   ├── class_distribution.png      # Bar chart of 4 multi-label scene frequencies
    │   ├── comparison.md               # Empirical comparative analysis & architectural rationales
    │   ├── experiment_log.csv          # Experimentation Logs
    │   ├── leakage_examples.png        # Visual before/after leakage proof pairs
    │   ├── leakage_report.json         # Exhaustive Hamming distance before/after leakage audit
    │   ├── near_duplicate_5_8.png      # Visual audit of residual near-duplicates at d in [6, 8]
    │   ├── pr_curves_comparison.png    # Precision-Recall curves comparison (Smoke vs. Fire)
    │   ├── resolution_distribution.png # Image dimension & aspect ratio histogram
    │   └── split_notes.md              # Cluster-based splitting methodology
    ├── splits/
    │   ├── train.csv                   # train partition (15,070 images)
    │   ├── val.csv                     # validation partition (3,229 images)
    │   └── test.csv                    # test partition (3,228 images)
    ├── src/
    │   ├── data/
    │   │   ├── clustering.py           # 64-bit DCT pHash & Union-Find cluster generator
    │   │   └── dataset.py              # PyTorch DFireDataset & multi-worker DataLoader
    │   ├── eval/
    │   │   └── metrics.py              # Multi-label metrics & temporal persistence filter
    │   ├── models/
    │   │   ├── adapted_resnet.py       # Adapted ResNet-18 (frozen trunk + custom head)
    │   │   ├── baseline_resnet.py      # Reference ResNet-18 (full fine-tuning)
    │   │   ├── Evidences.py            # Forward-hook shape tracer & diagram generator
    │   │   ├── scratch_cnn.py          # 4-stage Scratch CNN
    │   │   └── __init__.py             # Dynamic model factory
    │   ├── utils/
    │   │   └── seed.py                 # Deterministic seed generator
    │   ├── 01_dataset_audit.ipynb      # dataset inspection
    │   ├── 02_leakage_and_splits.ipynb # leakage audit & cluster exploration
    │   └── train.py                    # PyTorch training engine
    ├── tests/
    │   ├── conftest.py                 # Pytest test fixtures & configuration
    │   ├── test_dataset.py             # Data loading, transforms & shape assertions (4 tests)
    │   ├── test_leakage_report.py      # Exhaustive Hamming leakage verification (3 tests)
    │   └── test_temporal.py            # Causal temporal filter unit tests (4 tests)
    ├── dataset_card.md                 # Complete D-Fire dataset documentation card
    └── requirements.txt                # dependencies for Phase I
```

> **Git Tracking Architecture Note:** To maintain a clean, focused repository, internal inspection documents, developer automation (`scripts/`), hyperparameter tuning logs (`search_curves/`), educational notebooks (`notebooks/`), and raw image data (`data/`) are managed locally on the workstation and excluded from remote Git tracking via `.gitignore`. The core production model code, leak-free splits, configurations, test suite, and official benchmark results remain fully tracked in Git.

---

## 6. Experimental Benchmark Results

All evaluations were conducted on the leak-free test partition (3,228 images). Decision thresholds ($\tau^*$) and learning rates were selected **strictly on the validation set**.

### 6.1 Multi-Seed Benchmark Summary (Mean $\pm$ Std across Seeds 42, 43, 44)

| Performance Metric | Full Fine-Tuning (`Reference_ResNet18_Baseline`) | Adapted Backbone (`PYROS_Adapted_ResNet18`) | Custom Architecture (`Scratch_CNN`) |
| :--- | :---: | :---: | :---: |
| **Model Class** | `torchvision.models.resnet18` (ImageNet-1K v1) | Custom frozen trunk (`conv1`–`layer3`) + `layer4` + custom head | Custom 4-Stage Conv-BN-ReLU-MaxPool |
| **Total Parameters** | 11,177,538 | 11,242,434 | 405,474 |
| **Trainable Parameters** | 11,177,538 (100.0%) | 8,459,650 (75.2%) | 405,474 (100.0%) |
| **Frozen Parameters** | 0 (0.0%) | 2,782,784 (24.8%) | 0 (0.0%) |
| **Selected Learning Rate** | Backbone: 0.0003, Head: 0.003 | Backbone: 0.0003, Head: 0.003 | LR: 0.0005 |
| **Best Val Loss (Search)** | **0.3088** (Epoch 1) | **0.3551** (Epoch 1) | **0.3813** (Epoch 23) |
| **Optimal Val Threshold ($\tau^*$)** | 0.6500 $\pm$ 0.0436 | 0.5900 $\pm$ 0.1418 | 0.4967 $\pm$ 0.0306 |
| **Test Macro F1 (Mean $\pm$ Std)** | **0.8634 $\pm$ 0.0039** | **0.8494 $\pm$ 0.0054** | **0.8019 $\pm$ 0.0240** |
| **Test Macro Recall (Mean $\pm$ Std)** | **0.8250 $\pm$ 0.0154** | **0.8444 $\pm$ 0.0395** | **0.8649 $\pm$ 0.0156** |
| **Test Macro Precision (Mean $\pm$ Std)**| **0.9133 $\pm$ 0.0223** | **0.8601 $\pm$ 0.0407** | **0.7487 $\pm$ 0.0305** |
| **Test Smoke F1 (Mean $\pm$ Std)** | **0.8236 $\pm$ 0.0102** | **0.8107 $\pm$ 0.0083** | **0.7879 $\pm$ 0.0195** |
| **Test Fire F1 (Mean $\pm$ Std)** | **0.9032 $\pm$ 0.0133** | **0.8881 $\pm$ 0.0031** | **0.8159 $\pm$ 0.0292** |
| **Test False Alarm Rate (FAR)** | **0.0614 $\pm$ 0.0202** | **0.1536 $\pm$ 0.0775** | **0.2778 $\pm$ 0.0534** |
| *Per-Seed Test FAR (42 / 43 / 44)* | *0.0569 / 0.0881 / 0.0393* | *0.0562 / 0.2459 / 0.1585* | *0.2134 / 0.2758 / 0.3442* |
| **PR-AUC Smoke (Mean $\pm$ Std)** | **0.9372 $\pm$ 0.0104** | **0.9121 $\pm$ 0.0097** | **0.8545 $\pm$ 0.0212** |
| **PR-AUC Fire (Mean $\pm$ Std)** | **0.9565 $\pm$ 0.0040** | **0.9518 $\pm$ 0.0053** | **0.8862 $\pm$ 0.0341** |
| **Test FAR at Fixed $\ge 85\%$ Recall** | **0.0858 $\pm$ 0.0046** | **0.1165 $\pm$ 0.0308** | **0.3557 $\pm$ 0.1150** |
| *Per-Seed FAR at $\tau_{85}$ (42 / 43 / 44)* | *0.0894 / 0.0793 / 0.0888* | *0.0772 / 0.1524 / 0.1199* | *0.2568 / 0.2934 / 0.5169* |
| **Avg GPU Runtime per Run** | ~652.5 s | ~621.6 s | ~3661.1 s |

*Note: All numbers are directly verifiable against `Phase_I/results/benchmark_summary.json` and `Phase_I/results/experiment_log.csv`.*

### 6.2 Single-Run Test-Sampling Uncertainty (Seed 42 Bootstrap 95% Confidence Intervals)

> [!NOTE]
> **Bootstrap CI Note:** These confidence intervals reflect test-sampling uncertainty for the seed-42 run only (1,000 resamples), not inter-run variance across seeds.

| Metric | `Reference_ResNet18_Baseline` [95% CI] | `PYROS_Adapted_ResNet18` [95% CI] | `Scratch_CNN` [95% CI] |
| :--- | :---: | :---: | :---: |
| **Test Macro F1** | [0.8466 – 0.8688] | [0.8342 – 0.8581] | [0.8078 – 0.8322] |
| **Test Macro Recall** | [0.8065 – 0.8357] | [0.7720 – 0.8052] | [0.8540 – 0.8828] |
| **Test Macro Precision** | [0.8952 – 0.9215] | [0.9003 – 0.9271] | [0.7603 – 0.7941] |
| **Test False Alarm Rate** | [0.0450 – 0.0682] | [0.0441 – 0.0677] | [0.1932 – 0.2339] |

### 6.3 Training Dynamics and Checkpoint Selection (from `curves/*.csv`)

| Model | Seed | Total Epochs (Stopped) | Best Val Loss Epoch | Min Val Loss | Peak Val F1 Epoch | Peak Val Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Reference_ResNet18_Baseline`** | 42 | 5 | 1 | 0.3088 | 5 | 0.8682 |
| **`Reference_ResNet18_Baseline`** | 43 | 7 | 3 | 0.3300 | 7 | 0.8742 |
| **`Reference_ResNet18_Baseline`** | 44 | 6 | 2 | 0.3085 | 5 | 0.8685 |
| **`PYROS_Adapted_ResNet18`** | 42 | 5 | 1 | 0.3551 | 5 | 0.8708 |
| **`PYROS_Adapted_ResNet18`** | 43 | 5 | 1 | 0.3477 | 1 | 0.8592 |
| **`PYROS_Adapted_ResNet18`** | 44 | 6 | 2 | 0.3515 | 5 | 0.8602 |
| **`Scratch_CNN`** | 42 | 25 | 23 | 0.3813 | 23 | 0.8097 |
| **`Scratch_CNN`** | 43 | 24 | 20 | 0.3765 | 20 | 0.8151 |
| **`Scratch_CNN`** | 44 | 9 | 5 | 0.4977 | 6 | 0.7569 |

**Training Dynamics Observations:**

* Pretrained runs stopped after 5–7 epochs under validation loss early stopping (patience 4).
* Checkpoints selected by validation loss occurred early at epochs 1–3 (during or right after learning rate warmup), whereas validation macro F1 peaked around epoch 5 in most runs.
* The selected backbone learning rate ($3 \times 10^{-4}$) was the largest in the search grid.
* Only seeds 42–44 were evaluated, and all classification thresholds were chosen strictly on validation.

### 6.4 Project Target Criteria Evaluation

| Model Architecture | Default Threshold $\tau^*$ Evaluation | Threshold Tuned for $\ge 85\%$ Validation Recall ($\tau_{85}$) | Target Status |
| :--- | :--- | :--- | :---: |
| **`Reference_ResNet18_Baseline`** | Recall = 82.50%, **FAR = 6.14%** | **Achieved Recall = 85.4% $\pm$ 1.2%**, **FAR = 8.58% $\pm$ 0.46%** | **MEETS BOTH CRITERIA at $\tau_{85}$** |
| **`PYROS_Adapted_ResNet18`** | Recall = 84.44%, FAR = 15.36% | Achieved Recall = 86.8% $\pm$ 2.4%, FAR = 11.65% $\pm$ 3.08% | **Higher FAR at $\tau_{85}$ (Wide Seed Variance)** |
| **`Scratch_CNN`** | Recall = 86.49%, FAR = 27.78% | Achieved Recall = 89.9% $\pm$ 1.8%, FAR = 35.57% $\pm$ 11.50% | **Substantial False Alarm Penalty** |

---

## 7. Quickstart & Reproduction Guide

### 1. Environment Setup

The project requires Python 3.10 or above.

```powershell
# Activate virtual environment
.venv\Scripts\Activate.ps1

# Install PyTorch with CUDA 12.4 support:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install required dependencies:
pip install -r requirements.txt
```

### 2. How to Obtain the D-Fire Dataset

D-Fire is an external research dataset and is **not bundled in this repository**.

1. Download D-Fire from its official research release (`https://github.com/gaia-solutions-on-demand/DFireDataset` or `https://github.com/pedro-bv/DFireDataset`).
2. Place the unpacked `data/` folder directly in the repository root:

   ```text
   PYROS-.../
   ├── data/
   │   ├── train/ (images & labels)
   │   ├── val/
   │   └── test/
   ```
3. The dataset is covered by `.gitignore` and must never be committed.

### 3. Execute Automated Unit Test Suite

```powershell
pytest -v Phase_I/tests
# Expected Output: 11 passed (tracked core test suite) or 14 passed (full local workstation suite)
```

### 4. Verify Document Numbers Automatically

```powershell
python scripts/verify_document_numbers.py
# Validates numerical claims across README, comparison.md, and status reports against machine-readable logs
```

### 5. Regenerate Leak-Free Splits from Scratch

```powershell
python Phase_I/src/data/clustering.py
```

### 6. Train Models Individually

```powershell
# Train Reference Baseline:
python Phase_I/src/train.py --model Reference_ResNet18_Baseline --batch_size 64 --epochs 15 --backbone_lr 0.0003 --head_lr 0.003

# Train PYROS Adapted Model:
python Phase_I/src/train.py --model PYROS_Adapted_ResNet18 --batch_size 64 --epochs 15 --backbone_lr 0.0003 --head_lr 0.003

# Train Scratch CNN:
python Phase_I/src/train.py --model Scratch_CNN --batch_size 64 --epochs 25 --backbone_lr 0.0005 --head_lr 0.0005
```

### 7. Run Complete Multi-Seed Benchmark Suite

```powershell
python scripts/run_experiments.py
```

---

## 8. Limitations & Video Availability Status

### 8.1 Project Limitations

1. **Dataset:** All evaluations were conducted on D-Fire.
2. **Still Images:** Current evaluations are frame-level; temporal persistence on real continuous video streams has not been evaluated.
3. **pHash-Based Grouping:** Grouping used 64-bit DCT perceptual hash clustering ($d \le 4$).
4. **Residual Near-Duplicates:** While the split is clean at $d \le 4$ (0.00% leakage), **1,188 of 3,229 val images (36.8%)** and **854 of 3,228 test images (26.5%)** have a train neighbour at distance 6–8. Many of these pairs show the same fixed camera view or the same web scene, so test scores are likely optimistic, especially for AoF images. The split was not tightened because of compute time.
5. **Three Seeds:** Multi-seed evaluation was restricted to seeds 42, 43, 44 due to compute constraints.
6. **No External Test Set:** The model has not been validated on an independent wildfire benchmark (e.g., FLAME).
7. **Smoke Annotation Ambiguity:** Visual ambiguity between semi-transparent smoke and mountain haze introduces potential label noise.
8. **No Distant Plume Claims:** The model classifies scene-level presence in 224x224 crops; no claims are made regarding very early ignition sparks or distant horizon plumes.

### 8.2 Video Availability & Temporal Persistence Status

Temporal persistence evaluation on real video is planned for Phase II. I will try to implement it, subject to access to suitable video data, which has not been verified.

### 8.3 Remaining Unverified Items

1. **Dataset License:** Exact external redistribution license of D-Fire: not verified. Used strictly for academic research and educational evaluation in Deep Learning PBL.
2. **Video Availability:** Availability of the D-Fire raw video stream set: not verified.

---

## 9. Intellectual Property & Copyright

* **Copyright © 2026 Sajal Kapoor. All Rights Reserved.**
* This codebase, architecture implementation, and experimental work represent original intellectual property developed for academic evaluation in **Deep Learning PBL** at UPES, Dehradun.
* No open-source, public reuse, or permissive distribution license is granted for this repository. Unauthorized reproduction, modification, redistribution, or commercial use without express written permission is strictly prohibited.
* *Note:* The external D-Fire dataset retains its independent academic license under its respective authors (see Section 8.3).
