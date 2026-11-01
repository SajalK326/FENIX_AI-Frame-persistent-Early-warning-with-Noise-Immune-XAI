# **PYROS: Predictive YOLO Risk and Outbreak Surveillance Engine**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![CUDA Acceleration](https://img.shields.io/badge/CUDA-RTX%203050-green.svg)](https://developer.nvidia.com/cuda-zone)
[![Proprietary Project](https://img.shields.io/badge/License-Proprietary-red.svg)](#7-intellectual-property--copyright)

**Deep Learning PBL**  
* **Student Name:** Sajal Kapoor  
* **SAP ID:** 590011842  
* **Batch:** B. Tech CSE AIML B2 (3rd Year)  
* **Institution:** UPES, Dehradun  

---

## 1. Project Overview & Problem Statement
Wildfires cause devastating environmental and infrastructural damage when detection is delayed. Early warning camera feeds suffer from **high false-alarm rates (FAR)** caused by environmental lookalikes (mountain fog, sunsets, dust plumes, low-altitude clouds). 

**PYROS** is an end-to-end deep learning surveillance system designed to detect early smoke plumes and flame ignition from fixed wildfire towers and aerial drone imagery. It prioritizes **high recall ($\ge 85\%$)** while driving down false alarms ($< 10\%$) through rigorous hard-negative conditioning and selective transfer learning.

---

## 2. Architectural Blueprint: Baseline vs. Main Model

```
[Input Camera Frame: 224x224 RGB]
                 │
                 ├──► [1. Reference Baseline Model]
                 │    • Standard ResNet-18 Benchmark
                 │    • Off-the-shelf reference architecture from vision literature
                 │    • Serves as the comparative reference point
                 │
                 └──► [2. PYROS Main Project Model]
                      • Domain-adapted & fine-tuned from the reference model
                      • Early Layers Frozen: conv1, bn1, layer1, layer2, layer3
                      • High-Level Semantic Fine-Tuning: layer4 unfrozen
                      • Custom Projection Head: Linear(512->128) -> ReLU -> Dropout(0.3) -> Linear(128->3)
                      • Target Outputs: [0: Hard Negative/Neither, 1: Smoke, 2: Fire]
```

* **Baseline Model (`Reference_ResNet18_Baseline`):** Standard reference model from computer vision literature, establishing the baseline benchmark.
* **Main Project Model (`PYROS_Adapted_ResNet18`):** Adapted and fine-tuned specifically for environmental surveillance requirements. By freezing generic low-level edge extractors and fine-tuning high-level abstract representation layers with hard-negative balancing, it avoids catastrophic forgetting while adapting to semi-transparent smoke boundaries.

---

## 3. Dataset Audit & Governance (D-Fire)
The system is built upon the **D-Fire** dataset (Pedro Vinícius de Venâncio et al., Springer 2022):
* **Scale:** 21,527 high-resolution images across Train (14,122), Val (3,099), and Test (4,306).
* **Hard Negatives:** **45.7% (9,838 images)** are true negative scenes (clouds, fog, sunsets, arid terrain) crucial for training zero-fire discrimination.
* **Integrity:** 0 corrupt or unreadable files detected across the entire 21,527-sample corpus.
* **Leakage Discovery:** 64-bit DCT Perceptual Hashing (`imagehash.phash`) detected 753 duplicate frames in the raw open-source split, enabling our pipeline to isolate near-duplicate video bursts.

---

## 4. Repository Structure

```text
PYROS-Predictive-YOLO-Risk-and-Outbreak-Surveillance-Engine/
├── Phase_I/
│   ├── proposal/
│   │   └── one_page_proposal.md     # Official 1-page proposal for Phase I evaluation
│   ├── configs/
│   │   └── base.yaml                # Master configuration (seed=42, paths, hyperparameters)
│   ├── src/
│   │   ├── utils/
│   │   │   └── seed.py              # Bitwise deterministic seeding across NumPy, PyTorch & CUDA
│   │   ├── 01_dataset_audit.ipynb   # Interactive EDA & structural dataset audit
│   │   └── 02_leakage_and_splits.ipynb # Perceptual hash leakage verification & manifest generator
│   ├── splits/                      # Deterministic CSV manifests (train.csv, val.csv, test.csv)
│   ├── results/
│   │   ├── audit_summary.json       # Empirical statistical audit metrics
│   │   ├── leakage_report.json      # Cross-partition leakage findings
│   │   ├── class_distribution.png   # Category balance figure across splits
│   │   └── resolution_distribution.png # Dimensional and aspect ratio profiles
│   ├── logs/
│   │   ├── genai_log.csv            # Mandatory prompt-wise AI assistance & verification log
│   │   └── source_contribution_log.csv # Disclosures of external datasets, papers, and libraries
│   └── dataset_card.md              # Formal Dataset Card conforming to hackathon rubric
├── requirements.txt                 # Manifest of required dependencies
└── README.md
```

---

## 5. Quickstart & Reproduction

### 1. Environment Setup
```powershell
# Activate your virtual environment
.venv\Scripts\Activate.ps1

# Install PyTorch with CUDA acceleration (for RTX 3050):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install supporting data science libraries:
pip install -r requirements.txt
```

### 2. Verify Deterministic Seed
```powershell
python Phase_I/src/utils/seed.py
# Output: [PYROS] Deterministic seed set successfully: 42
```

### 3. Run Audit & Splitting Notebooks
Open and run in your IDE / Jupyter environment:
1. `Phase_I/01_dataset_audit.ipynb`
2. `Phase_I/02_leakage_and_splits.ipynb`

---

## 6. Compliance & Responsible Use
* **Non-Surveillance Statement:** PYROS is engineered exclusively for environmental hazard monitoring (forest canopy, vegetation smoke plumes, industrial burn facilities). It does not capture or process facial biometrics, license plates, or private property telemetry.

---

## 7. Intellectual Property & Copyright
* **Copyright © 2026 Sajal Kapoor. All Rights Reserved.**
* This codebase, architecture implementation, and experimental work represent original intellectual property developed for academic evaluation in **Deep Learning PBL**.
* No open-source, public reuse, or permissive distribution license is granted for this repository. Unauthorized reproduction, modification, redistribution, or commercial use without express written permission is strictly prohibited.
* *Note:* The external D-Fire dataset retains its independent academic license under its respective authors.
