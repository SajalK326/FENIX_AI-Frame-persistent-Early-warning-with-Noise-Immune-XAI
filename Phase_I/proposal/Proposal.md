# Phase I Project Proposal: FENIX AI

**FENIX AI: Frame-persistent Early-warning with Noise-Immune XAI**
**Deep Learning PBL**  

* **Student Name:** Sajal Kapoor
* **SAP ID:** 590011842
* **Batch:** B. Tech CSE AIML B2 (3rd Year)
* **Institution:** UPES, Dehradun  

---

## 1. Problem Statement

* **Industry Domain:** Environmental Hazard Monitoring & Forest Fire Protection.
* **Target Users:** Forest rangers, wildfire surveillance station operators, and emergency disaster response teams.
* **Context:** Remote camera towers and drone monitoring feeds operating continuously across extensive wilderness terrain. Current systems suffer from high false alarm rates (triggered by dust clouds, sunsets, and morning fog) or slow response times that allow small ignition sparks to spread into uncontainable wildfires.
* **Success Criteria:** A deep learning vision engine achieving **Recall $\ge 85\%$** on early smoke/fire occurrences while reducing the **False Alarm Rate (FAR) to $< 10\%$** on complex non-fire atmospheric scenes.

---

## 2. Metrics & Operational Definitions

* **Image-Level False Alarm Rate ($\text{FAR}_{\text{image}}$):** The proportion of true negative environmental frames (neither smoke nor fire present) where the model falsely predicts smoke or fire:
  $$\text{FAR}_{\text{image}} = \frac{\sum [(\hat{y}_{\text{smoke}} = 1 \lor \hat{y}_{\text{fire}} = 1) \land (y_{\text{smoke}} = 0 \land y_{\text{fire}} = 0)]}{N_{\text{neither}}}$$
* **Video-Level False Alarm Rate ($\text{FAR}_{\text{video}}$):** The frequency of false alarm alert events triggered per hour across continuous camera streams after applying a multi-frame temporal persistence filter ($k$ consecutive positive detections within an $N$-frame window).
* **Multi-Label Recall:** The macro-averaged recall across independent smoke and fire detection channels:
  $$\text{Recall}_{\text{macro}} = \frac{\text{Recall}_{\text{smoke}} + \text{Recall}_{\text{fire}}}{2}$$

---

## 3. Dataset Audit & Data Governance

* **Primary Dataset:** **D-Fire** (de Venâncio, Lisboa, and Barbosa, 2022).
* **Hard Negatives:** 45.70% (9,838 images) of the dataset contains pure negative scenes (fog, clouds, mountain shadows, dusk lighting) ensuring rigorous false alarm penalization.
* **Leakage-Proof Splitting:** Exact 64-bit DCT perceptual hash clustering ($d \le 4$, Union-Find) eliminates video burst contamination, establishing a 70/15/15 leak-free split (15,070 Train / 3,229 Val / 3,228 Test) with 0.00% cross-split leakage at $d \le 4$.
* **Integrity:** Zero corrupt images detected across the entire 21,527-sample corpus.

---

## 4. Architectural Suite & Phase I Empirical Findings

1. **`Reference_ResNet18_Baseline` (Full Fine-Tuning):** Initialized with ImageNet-1K weights (`ResNet18_Weights.IMAGENET1K_V1`), all 11,177,538 parameters fine-tuned with differential learning rates (backbone: 0.0003, head: 0.003).
   * **Empirical Result:** Achieved **Macro F1 = 0.8634 $\pm$ 0.0039**, **FAR = 6.14% $\pm$ 2.02%**, and **FAR = 8.58% $\pm$ 0.46% at fixed $\ge 85\%$ recall ($\tau_{85} \approx 0.60$)** across three random seeds.
2. **`PYROS_Adapted_ResNet18` (Selective Layer Freezing):** Early layers (`conv1` through `layer3`, 2.78M params) frozen with BatchNorm in permanent eval mode; `layer4` and custom head fine-tuned.
   * **Empirical Finding on Freezing:** Freezing the trunk did not improve macro F1 (0.8494 $\pm$ 0.0054) or false alarm rate (0.1536 $\pm$ 0.0775) in this setup. Adapted's test FAR varied widely across seeds (Seed 42: 0.0562, Seed 43: 0.2459, Seed 44: 0.1585). The FAR-at-85%-recall difference (0.0858 $\pm$ 0.0046 for Reference vs. 0.1165 $\pm$ 0.0308 for Adapted) is based on three seeds and is suggestive, not conclusive.
3. **`Scratch_CNN` (Architectural Control):** 4-stage Conv-BN-ReLU network (405,474 parameters) trained from random Kaiming initialization.
   * **Empirical Finding:** Achieved Macro F1 = 0.8019 $\pm$ 0.0240 and FAR = 27.78% $\pm$ 5.34%, proving that ImageNet pretraining contributes a **+6.15 percentage point gain** in F1 and a **21.64 percentage point reduction** in false alarms.

---

## 5. Innovation Hypothesis & Phase II Experiment Plan

* **Phase II Goal & Testable Hypothesis:**  
  *Temporal persistence evaluation on real video is planned for Phase II. I will try to implement it, subject to access to suitable video data, which has not been verified. If continuous video is unavailable, persistence filtering will be evaluated on ordered image sequences only if their temporal order can be verified.*  
  *Target Hypothesis:* Integrating hard-negative training with multi-frame temporal persistence filtering ($k=3$ window constraint) is hypothesized to reduce video-level false alarm events by at least **35%** relative to the single-frame baseline (`Reference_ResNet18_Baseline` operating at $\tau_{85}$, single-frame $\text{FAR} = 8.58\%$) while maintaining the $\ge 85\%$ early hazard recall target.
* **Controlled Phase II Ablations:**
  1. *Ablation 1:* Hard-Negative Impact - Train with vs. without the 9,838 negative frames to quantify direct impact on image-level FAR.
  2. *Ablation 2:* Temporal Persistence Filtering - Benchmark single-frame predictions vs. rolling temporal persistence windows ($k \in [3, 5]$) on verified continuous video sequences to evaluate target $\text{FAR}_{\text{video}}$ reduction.
  3. *Ablation 3:* Spatial Object Detection Head - Couple YOLOv8 bounding-box detection heads to the fine-tuned ResNet-18 backbone to localize ignition coordinates.

---

## 6. Responsible AI & Surveillance Safeguard Statement

* **Intended Use:** Detection of open flames, embers, and rising smoke plumes in wildland and forest environments.
* **Surveillance Safeguard:** FENIX AI is strictly designed for environmental hazard detection. The pipeline does not perform human facial recognition, license plate reading, or private individual tracking. All data processing conforms to privacy-preserving environmental telemetry standards.
