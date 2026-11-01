# Phase I Project Proposal: PYROS

**PYROS: Predictive YOLO Risk and Outbreak Surveillance Engine**  
**Deep Learning PBL**  

* **Submitted by:** Sajal Kapoor
* **SAP ID:** 590011842
* **Course:** B. Tech CSE (3rd Year)
* **Batch:** AIML B2
* **Institution:** UPES Dehradun  

---

## 1. Problem Statement

* **Industry Domain:** Environmental Hazard Monitoring & Forest Fire Protection.
* **Target Users:** Forest rangers, wildfire surveillance station operators, and emergency disaster response teams.
* **Context:** Remote camera towers and drone monitoring feeds operating continuously across extensive wilderness terrain. Current systems suffer from high false alarm rates (triggered by dust clouds, sunsets, and morning fog) or slow response times that allow small ignition sparks to spread into uncontainable wildfires.
* **Success Criteria:** A deep learning vision engine achieving **Recall $\ge 85\%$** on early smoke/fire occurrences while reducing the **False Alarm Rate (FAR) to $< 10\%$** on complex non-fire atmospheric scenes.

---

### 2. Syllabus Alignment & Hardware Feasibility

* **Core Concepts Applied:** Deep CNN feature extraction, transfer learning, layer freezing vs. selective fine-tuning, custom classification head projection, AdamW optimizer, cosine annealing learning rate scheduling, class-weighted loss, and perceptual hash deduplication.
* **Compute Infrastructure:** Local training and inference accelerated by an **NVIDIA GeForce RTX 3050 Laptop GPU** with CUDA 12.4 support, enabling rapid gradient convergence without cloud quota limits.

---

### 3. Dataset Audit & Data Governance

* **Primary Dataset:** **D-Fire**
* **Hard Negatives:** ~46% of the dataset contains pure negative scenes (fog, clouds, mountain shadows, dusk lighting) ensuring rigorous false alarm penalization.
* **Leakage-Proof Splitting:** Perceptual hashing prevents identical video frames from leaking across train and test partitions.
* **Integrity:** Zero corrupt images detected across the entire dataset.

---

### 4. Architectural Blueprint

1. **Baseline Model (`Reference_ResNet18_Baseline`):** A standard, off-the-shelf reference vision model (ResNet-18) serving as the published literature baseline against which all domain adaptations are measured.
2. **Main Model (`PYROS_Adapted_ResNet18`):** The reference architecture fine-tuned and domain-adapted specifically for environmental hazard surveillance:
   * **Selective Layer Freezing:** Generic low-level feature extractors (`conv1`, `bn1`, `layer1`, `layer2`, `layer3`) are frozen to preserve generalized edge and texture representations.
   * **Domain Fine-Tuning:** High-level semantic layers (`layer4`) are unfrozen and fine-tuned to capture diffuse smoke gradients and flame morphology.
   * **Custom Classification Head:** A custom multi-layer projection head (`Linear(512 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 3)`) mapping to 3 target environmental states: `[0: Hard Negatives/Clouds, 1: Smoke, 2: Fire]`.

---

### 5. Innovation Hypothesis & Phase II Experiment Plan
* **Testable Hypothesis:** *"Curating a dedicated hard-negative training regime combined with selective layer fine-tuning and multi-frame temporal confidence smoothing will decrease wildfire false alarms by at least 35% without degrading early ignition recall."*
* **Controlled Phase II Ablations:**
  1. *Ablation 1:* Impact of hard-negative inclusion (with vs. without 9,838 negative frames) on precision and FAR.
  2. *Ablation 2:* Single-frame classification vs. temporal confidence smoothing across sequential video frames.
  3. *Ablation 3:* Standard Reference Baseline vs. PYROS Domain-Adapted Fine-Tuned Model.

---

### 6. Responsible AI & Surveillance Safeguard Statement
* **Intended Use:** Detection of open flames, embers, and rising smoke plumes in wildland and forest environments.
* **Surveillance Safeguard:** PYROS is strictly designed for environmental hazard detection. The pipeline does not perform human facial recognition, license plate reading, or private individual tracking. All data processing conforms to privacy-preserving environmental telemetry standards.

