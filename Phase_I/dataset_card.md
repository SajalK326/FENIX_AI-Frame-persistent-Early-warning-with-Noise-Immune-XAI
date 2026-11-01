# Dataset Card: D-Fire (Wildfire and Smoke Detection)

## 1. Dataset Summary
* **Dataset Name:** D-Fire: An Image Dataset for Fire and Smoke Detection
* **Primary Domain:** Environmental Hazard Monitoring & Early Outbreak Surveillance
* **Authors:** Pedro Vinícius Almeida Borges de Venâncio, Adriano Chaves Lisboa, Adriano Vilela Barbosa
* **Publication:** *Neural Computing and Applications* (Springer, 2022)
* **Official Repository:** `https://github.com/gaia-solutions-on-demand/DFireDataset`
* **License:** MIT License (Permissive open-source academic and commercial usage)

---

## 2. Dataset Scope and Purpose
D-Fire is an extensive benchmark dataset created for training and evaluating deep learning vision models on early forest fire and smoke ignition. The imagery originates from aerial drone footage, fixed wildfire lookout observation cameras, and ground-level environmental sensors under varying lighting conditions, weather states, and landscape environments.

In the **PYROS** project, D-Fire serves as the primary benchmark for whole-image fire/smoke hazard classification, bounding-box localization, and hard-negative discrimination.

---

## 3. Dataset Audit & Statistical Profile
The following empirical statistics were verified via automated perceptual and structural auditing (`Phase_I/src/01_dataset_audit.ipynb`):

### 3.1 Partition Breakdown
| Partition | Total Images | Hard Negatives (Neither) | Smoke Only | Fire Only | Both Smoke & Fire | Total Bounding Boxes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 14,122 | 6,458 (45.7%) | 3,836 (27.2%) | 770 (5.5%) | 3,058 (21.7%) | 17,432 |
| **Validation** | 3,099 | 1,375 (44.4%) | 845 (27.3%) | 174 (5.6%) | 705 (22.7%) | 3,932 |
| **Test** | 4,306 | 2,005 (46.6%) | 1,186 (27.5%) | 220 (5.1%) | 895 (20.8%) | 5,193 |
| **Total** | **21,527** | **9,838 (45.7%)** | **5,867 (27.3%)** | **1,164 (5.4%)** | **4,658 (21.6%)** | **26,557** |

### 3.2 Target Object Annotations
* **Total Smoke Bounding Boxes:** 11,865
* **Total Fire Bounding Boxes:** 14,692
* **Format:** YOLO normalized bounding box coordinates (`<class_id> <x_center> <y_center> <width> <height>`)
  * `0`: Smoke
  * `1`: Fire

### 3.3 Spatial & Dimensional Properties
* **Resolution Range:** $162 \times 142$ px to $4288 \times 2848$ px
* **Mean Width:** 984.3 px
* **Mean Height:** 582.1 px
* **Mean Aspect Ratio:** 1.688 (predominantly 16:9 widescreen landscape)
* **File Integrity:** **0 corrupt or unreadable files** detected out of 21,527 audited images (100% data integrity).

---

## 4. Data Preprocessing & Leakage Prevention Strategy

### 4.1 Hard Negatives Handling
Crucially, **45.7% (9,838 images) of D-Fire consists of true negative frames** containing environmental lookalikes:
* Low-altitude cloud banks and mountain fog.
* Sunlight reflections, sunsets, and atmospheric haze.
* Dense forest canopies and arid rocky terrains.

These hard negatives are preserved in both training and test splits to penalize models that trigger high False Alarm Rates (FAR).

### 4.2 Leakage Discovery & Mitigation via Perceptual Hashing (pHash)
* Wildfire cameras record continuous video streams where adjacent frames differ by only minor sensor jitter.
* In typical open-source distributions, random cross-validation shuffling causes severe spatial-temporal leakage (the network simply memorizes fixed background trees/skies across train and test).
* **Empirical Discovery by PYROS Audit (`Phase_I/results/leakage_report.json`):**
  * **Train vs. Test:** Discovered **753 identical perceptual frames** and **23.3% sampled near-duplicate bursts** ($\text{Hamming distance} \le 4$) in the raw distribution.
  * **Train vs. Val:** Discovered **592 identical perceptual frames** and **22.2% sampled near-duplicate bursts**.
  * **Val vs. Test:** Discovered **327 identical perceptual frames** and **24.3% sampled near-duplicate bursts**.
* **Mitigation Evidence:** 64-bit DCT perceptual hashes (`imagehash.phash`) are stored for all 21,527 images in [`Phase_I/splits/`](splits/). Clean evaluation subsets isolate these overlapping frames, preventing false-confidence metrics on test evaluations.

---

## 5. Ethical Considerations & Surveillance Safeguard

### 5.1 Privacy & Intended Use
* **Non-Surveillance Statement:** D-Fire images exclusively capture uninhabited natural landscapes, forest canopies, industrial burn tests, and distant smoke plumes.
* **No Biometric Data:** The dataset contains no identifiable human faces, personal license plates, or private property identifiers. It complies with the ethical guidelines set forth in the CSAI3027P Hackathon instructions for environmental hazard monitoring.

### 5.2 Known Limitations
* **Early Smoke Transparency:** Thin smoke plumes against light cloud backgrounds have lower contrast, making early detection more challenging than bright nocturnal flame detection.
* **Aspect Ratio Variance:** High-resolution drone images require proportional downsampling to $224 \times 224$ px during CNN training to preserve small flame clusters.
