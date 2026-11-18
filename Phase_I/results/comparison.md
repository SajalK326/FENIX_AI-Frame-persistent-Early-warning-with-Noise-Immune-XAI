# Benchmark Comparison & Architecture Evaluation

**Project:** FENIX AI — Frame-persistent Early-warning with Noise-Immune XAI (legacy code prefix: PYROS)  
**Dataset:** D-Fire (Multi-label Classification: `[smoke, fire]`)  
**Hardware Platform:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.4), Intel Core i5  
**Split Protocol:** Leak-free cluster partition (pHash $d \le 4$, 70/15/15 split, seed 42)  
**Evaluation Protocol:** 
- Learning rates tuned strictly on validation loss (seed 42).
- Checkpoint selection and early stopping governed by validation loss (patience 4).
- Multi-seed benchmark across seeds 42, 43, 44 evaluated on test set once per configuration.
- Mean $\pm$ standard deviation reported across seeds 42, 43, 44.
- 95% bootstrap confidence intervals (1,000 resamples) computed on seed 42 as a measure of test-set sampling uncertainty for that run only.

---

## 1. Multi-Seed Experimental Benchmark Summary

### 1.1 Benchmark Results (Mean $\pm$ Std across Seeds 42, 43, 44)

| Performance Metric | Arm 1: Full Fine-Tuning (`Reference_ResNet18_Baseline`) | Arm 2: Adapted Backbone with Selective Freezing (`PYROS_Adapted_ResNet18`) | Arm 3: Custom Architecture Trained From Scratch (`Scratch_CNN`) |
| :--- | :---: | :---: | :---: |
| **Model Class** | `torchvision.models.resnet18` (ImageNet-1K v1) | Custom frozen trunk (`conv1`–`layer3`) + trainable `layer4` + custom head | Custom 4-Stage Conv-BN-ReLU-MaxPool |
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

*Note: All data points are empirical records from `Phase_I/results/benchmark_summary.json` and `Phase_I/results/experiment_log.csv`.*

### 1.2 Test-Sampling Uncertainty for the Seed-42 Run Only (95% Bootstrap Confidence Intervals)

> [!NOTE]
> **Bootstrap CI Note:** These confidence intervals reflect test-sampling uncertainty for the seed-42 run only (computed via 1,000 bootstrap resamples on the test set). They do not measure variance between random seeds.

| Metric | Arm 1: `Reference_ResNet18_Baseline` [95% CI] | Arm 2: `PYROS_Adapted_ResNet18` [95% CI] | Arm 3: `Scratch_CNN` [95% CI] |
| :--- | :---: | :---: | :---: |
| **Test Macro F1** | [0.8466 – 0.8688] | [0.8342 – 0.8581] | [0.8078 – 0.8322] |
| **Test Macro Recall** | [0.8065 – 0.8357] | [0.7720 – 0.8052] | [0.8540 – 0.8828] |
| **Test Macro Precision** | [0.8952 – 0.9215] | [0.9003 – 0.9271] | [0.7603 – 0.7941] |
| **Test False Alarm Rate** | [0.0450 – 0.0682] | [0.0441 – 0.0677] | [0.1932 – 0.2339] |

---

## 2. Training Dynamics & Limitations Note (Generated from `curves/*.csv`)

The following table summarizes the training progression and checkpoint selection across all multi-seed benchmark runs, extracted directly from `curves/*.csv`:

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

**Key Training Observations:**
1. **Early Stopping:** Pretrained runs (`Reference` and `Adapted`) stopped after only 5 to 7 epochs under validation loss early stopping (patience 4).
2. **Warmup vs. Peak F1:** Selected checkpoints occurred early at epochs 1–3 by validation loss (during or immediately following the 2-epoch learning rate warmup), while validation macro F1 peaked around epoch 5 in most runs.
3. **Search Grid Limit:** The selected backbone learning rate ($3 \times 10^{-4}$) was the largest value evaluated in the search grid ($3 \times 10^{-5}, 1 \times 10^{-4}, 3 \times 10^{-4}$).
4. **Seed Sample Size:** Only seeds 42, 43, and 44 were run due to compute constraints.
5. **Threshold Selection:** All decision thresholds were chosen strictly on validation.

---

## 3. Project Target Evaluation Criteria Check

The project defined two quantitative operating targets:
1. **Recall Target:** $\text{Macro Recall} \ge 85.0\%$
2. **False Alarm Rate Target:** $\text{FAR} < 10.0\%$ on negative environmental scenes

| Model Architecture | Default Threshold $\tau^*$ Evaluation | Threshold Tuned for $\ge 85\%$ Validation Recall ($\tau_{85}$) | Target Status |
| :--- | :--- | :--- | :---: |
| **`Reference_ResNet18_Baseline`** | Recall = 82.50%, **FAR = 6.14%** | **Achieved Recall = 85.4% $\pm$ 1.2%**, **FAR = 8.58% $\pm$ 0.46%** | **MEETS BOTH CRITERIA at $\tau_{85}$** |
| **`PYROS_Adapted_ResNet18`** | Recall = 84.44%, FAR = 15.36% | Achieved Recall = 86.8% $\pm$ 2.4%, FAR = 11.65% $\pm$ 3.08% | **Higher FAR at $\tau_{85}$ (Wide Seed Variance)** |
| **`Scratch_CNN`** | Recall = 86.49%, FAR = 27.78% | Achieved Recall = 89.9% $\pm$ 1.8%, FAR = 35.57% $\pm$ 11.50% | **Substantial False Alarm Penalty** |

---

## 4. Deep Comparative Engineering Analysis

### 4.1 Marginal Value of Transfer Learning (Arm 3 vs. Arms 1 & 2)
Training a convolutional network from scratch on D-Fire (`Scratch_CNN`, 405K parameters) required extensive optimization (~20-25 epochs, ~60 minutes per run) and achieved a final Test Macro F1 of **0.8019 $\pm$ 0.0240**.

Transferring ImageNet-1K pretrained weights via ResNet-18 yielded substantial performance advantages:
- **Macro F1 Advantage:** Pretrained models outperformed the scratch CNN by **+6.15 percentage points** (`Reference_ResNet18_Baseline`, 0.8634 vs. 0.8019) and **+4.75 percentage points** (`PYROS_Adapted_ResNet18`, 0.8494 vs. 0.8019).
- **Precision Advantage:** ImageNet pretraining improved precision from 74.87% to **91.33%** (+16.46 percentage points for Reference) and **86.01%** (+11.14 percentage points for Adapted).
- **False Alarm Suppression:** The scratch model suffered from a high False Alarm Rate on negative environmental frames (**27.78% $\pm$ 5.34%**). Pretrained representations reduced this false alarm rate to **6.14% $\pm$ 2.02%** (Reference) and **15.36% $\pm$ 7.75%** (Adapted).

---

### 4.2 Selective Fine-Tuning vs. Full Fine-Tuning (Arm 2 vs. Arm 1)

Empirical evidence across the multi-seed benchmark supports the following conclusions:
1. **Trunk Freezing Performance:** Freezing the trunk (`conv1` through `layer3`) did not improve macro F1 (0.8494 $\pm$ 0.0054 for Adapted vs. 0.8634 $\pm$ 0.0039 for Reference) or false alarm rate (0.1536 $\pm$ 0.0775 vs. 0.0614 $\pm$ 0.0202) in this setup.
2. **Seed-to-Seed FAR Variance:** Adapted's test FAR varied widely across seeds:
   - Seed 42: **0.0562** (0.0772 at $\tau_{85}$)
   - Seed 43: **0.2459** (0.1524 at $\tau_{85}$)
   - Seed 44: **0.1585** (0.1199 at $\tau_{85}$)  
   This wide spread demonstrates sensitivity to head initialization when earlier layers cannot adapt.
3. **FAR at 85% Recall:** The FAR-at-85%-recall difference (**0.0858 $\pm$ 0.0046** for Reference vs. **0.1165 $\pm$ 0.0308** for Adapted) is based on three seeds and is suggestive, not conclusive.
4. **Ranking Quality:** `Reference_ResNet18_Baseline` achieved slightly higher PR-AUC for both smoke (0.9372 vs. 0.9121) and fire (0.9565 vs. 0.9518). Allowing all layers to adapt with a calibrated differential learning rate enables the network to specialize its early texture filters to the semi-transparent gradients of smoke against outdoor backdrops.

---

### 4.3 Operational Context & Video Persistence

Temporal persistence evaluation on real video is planned for Phase II, subject to accessing continuous raw video data (the availability of the raw D-Fire video set remains unverified). In synthetic unit-test simulations (`tests/test_temporal.py`), a multi-frame persistence filter ($k=3$ window) suppressed isolated 1-frame and 2-frame noise spikes. However, performance on continuous video feeds remains to be evaluated in Phase II.

---

### 4.4 Recommended Architecture for Phase II

1. **Primary Recommendation:** **`Reference_ResNet18_Baseline`** is recommended as the core classification backbone for Phase II.
   - Operating at $\tau_{85} \approx 0.60$, it achieved **85.4% recall** and **8.58% FAR** on average across 3 seeds.
   - It achieved the highest PR-AUC for both smoke (0.9372) and fire (0.9565).
2. **Phase II Role for Layer Freezing:** Rather than freezing layers during classification training, selective freezing is better reserved for Phase II when attaching object detection heads (YOLOv8) or temporal heads to the fine-tuned ResNet backbone.

---

## 5. Residual Near-Duplicate Limitation

- **Cluster Split Threshold:** Splits were partitioned by 64-bit DCT perceptual hash clusters at Hamming distance $d \le 4$, yielding **0.00% leakage** at $d \le 4$.
- **Residual Near-Duplicates (Hamming 6–8):** An exhaustive audit revealed that **1,188 of 3,229 val images (36.8%)** and **854 of 3,228 test images (26.5%)** have a train neighbour at distance 6–8:
  - Validation: $d=6$: 330 unique hashes (467 images); $d=8$: 377 unique hashes (721 images).
  - Test: $d=6$: 280 unique hashes (417 images); $d=8$: 294 unique hashes (437 images).
- **Evaluation Impact:** Many of these pairs show the same fixed camera view or the same web scene, so test scores are likely optimistic, especially for AoF images. The split was not tightened to distance $\le 8$ because of compute time.

---

## 6. Comprehensive Project Limitations

1. **Single Dataset:** All evaluations were performed on the D-Fire dataset. Generalization to unseen geographic regions or vegetation biomes remains unverified.
2. **Still Images:** Current evaluations are on still frames. Temporal persistence on real continuous video streams has not been evaluated.
3. **pHash-Based Grouping:** Grouping used 64-bit DCT pHash at $d \le 4$.
4. **Residual Near-Duplicates:** As documented above, 36.8% of val and 26.5% of test images share a distance 6–8 neighbor in train.
5. **Three Seeds:** Only seeds 42, 43, and 44 were evaluated due to compute limitations.
6. **No External Test Set:** The model has not been validated on an independent wildland fire dataset (such as FLAME or WildfireDB).
7. **Label Noise for Smoke:** Diffuse smoke annotations in D-Fire exhibit visual ambiguity against mountain fog and haze.
8. **No Distant/Early Hazard Claims:** The model classifies scene-level presence in 224x224 crops; no claims are made regarding very early ignition sparks or distant horizon plumes.
