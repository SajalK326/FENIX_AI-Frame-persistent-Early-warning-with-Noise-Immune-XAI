# Dataset Card: D-Fire (Wildfire and Smoke Detection)

## 1. Dataset Summary

* **Dataset Name:** D-Fire: An Image Dataset for Fire and Smoke Detection
* **Primary Domain:** Environmental Hazard Monitoring & Early Outbreak Surveillance
* **Authors:** Pedro Vinícius A. B. de Venâncio, Adriano Chaves Lisboa, and André Cavalcante Rocha Martins Barbosa
* **Publication Reference:** *Neural Computing and Applications* (Springer, 2022), DOI: `10.1007/s00521-022-07267-w`
* **Repository Origin:** `https://github.com/gaia-solutions-on-demand/DFireDataset` (also mirrored at `https://github.com/pedro-bv/DFireDataset`)
* **Data Origin:** Images were collected mainly from the Internet and Apaga o Fogo surveillance cameras, plus fire tests and synthetic images (de Venâncio, Lisboa, and Barbosa, 2022).
* **Licensing Status:** Non-commercial academic research and university educational evaluation (see Section 8 for verification notice).
* **Video Availability:** Curated whole-scene still images (21,527 frames); raw continuous video streams addressed in Section 8.

---

## 2. Dataset Scope and Integration in FENIX AI

In the **FENIX AI** (Frame-persistent Early-warning with Noise-Immune XAI; legacy project code prefix: PYROS) project, D-Fire serves as the empirical foundation for Phase I whole-scene multi-label hazard classification ($[\text{smoke}, \text{fire}] \in \{0, 1\}^2$) and hard-negative discrimination.

The dataset captures diverse ecological settings, including:

* High-altitude wildfire lookout camera stations (*Apaga o Fogo* surveillance network).
* Ground-level wildland-urban interface (WUI) fire tests.
* Diverse aerial vantage points and landscape vistas.
* Challenging negative lookalikes (atmospheric clouds, dense mountain fog, dust plumes, sunset glints).

---

## 3. Dataset Audit & Statistical Profile (Empirically Verified)

All metrics and counts reported below were exhaustively computed on disk via `Phase_I/src/data/clustering.py` and `Phase_I/src/01_dataset_audit.ipynb`:

### 3.1 Partition Breakdown (PYROS Leak-Free Split)

All 21,527 images were clustered using 64-bit DCT perceptual hashing (`imagehash.phash`) at Hamming distance threshold $d \le 4$. Whole clusters were allocated into 70% Train, 15% Validation, and 15% Test partitions stratified by multi-label category:

| Partition | Total Images | Negative (Neither) | Smoke Only | Fire Only | Both Smoke & Fire | Partition Proportion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train Split** | 15,070 | 6,886 (45.70%) | 4,107 (27.25%) | 816 (5.41%) | 3,261 (21.64%) | **70.01%** |
| **Validation Split** | 3,229 | 1,476 (45.71%) | 880 (27.25%) | 174 (5.39%) | 699 (21.65%) | **15.00%** |
| **Test Split** | 3,228 | 1,476 (45.72%) | 880 (27.26%) | 174 (5.39%) | 698 (21.62%) | **14.99%** |
| **Total Corpus** | **21,527** | **9,838 (45.70%)** | **5,867 (27.25%)** | **1,164 (5.41%)** | **4,658 (21.64%)** | **100.00%** |

### 3.2 Target Annotation Format & Class Representation

* **Annotation Convention:** YOLO normalized bounding boxes (`<class_id> <x_center> <y_center> <width> <height>`).
  * `0`: Smoke
  * `1`: Fire
* **Multi-Label Binary Target Vector:** $[\text{smoke}, \text{fire}]$:
  * Neither (Negative): `[0, 0]` (9,838 images)
  * Smoke Only: `[1, 0]` (5,867 images)
  * Fire Only: `[0, 1]` (1,164 images)
  * Both Smoke & Fire: `[1, 1]` (4,658 images)
* **Positive Class Frequencies in Training Set (for BCE pos_weight):**
  * Smoke positive: 7,368 frames (negative: 7,702) $\implies \text{pos\_weight} = 7702 / 7368 = \mathbf{1.0453}$
  * Fire positive: 4,077 frames (negative: 10,993) $\implies \text{pos\_weight} = 10993 / 4077 = \mathbf{2.6963}$

### 3.3 Spatial & Dimensional Properties

* **Resolution Range:** $162 \times 142$ px to $4288 \times 2848$ px
* **Mean Width:** 984.3 px | **Mean Height:** 582.1 px
* **Aspect Ratio:** Predominantly 16:9 widescreen landscape (mean aspect ratio = 1.688).
* **Integrity Audit:** **0 corrupt, truncated, or unreadable image files** out of 21,527 audited files.

---

## 4. Cross-Partition Data Leakage & Mitigation

### 4.1 Discovery of Severe Leakage in Original D-Fire Distribution

An exhaustive pairwise 64-bit pHash audit revealed that the raw D-Fire partitions exhibited catastrophic near-duplicate contamination due to video burst slicing:

* **Train vs. Test:** 753 exact pHash matches ($d = 0$) affecting 3,679 images, and **11,941 cross-split pairs** at Hamming distance $d \le 4$ affecting **7,352 images** (45.8% of the raw test set).
* **Train vs. Val:** 592 exact matches affecting 2,898 images, and **9,053 near-duplicate pairs** at $d \le 4$ affecting **6,357 images**.

### 4.2 Verified Mitigation in PYROS (`Phase_I/results/leakage_report.json`)

By clustering images into 12,205 transitive connected components with an exact Union-Find algorithm and allocating whole clusters:

* **Cross-Split Leakage at $d = 0$:** **0 images** (0 shared hashes across Train-Val, Train-Test, Val-Test).
* **Cross-Split Leakage at $d \le 4$:** **0 images** (0 pairs across all partitions).

---

## 5. Residual Near-Duplicate Limitation

* **Deduplication Threshold:** The split is verified clean at Hamming distance $d \le 4$ (0.00% cross-split leakage).
* **Residual Near-Duplicates (Hamming 6–8):** An exhaustive distance audit revealed that **1,188 of 3,229 val images (36.8%)** and **854 of 3,228 test images (26.5%)** have a train neighbour at distance 6–8:
  * Validation to Train: distance 6: 330 unique hashes (467 images); distance 8: 377 unique hashes (721 images). Total 5–8: 707 unique hashes, 1,188 images (36.8%).
  * Test to Train: distance 6: 280 unique hashes (417 images); distance 8: 294 unique hashes (437 images). Total 5–8: 574 unique hashes, 854 images (26.5%).
* **Evaluation Impact:** Many of these pairs show the same fixed camera view or the same web scene, so test scores are likely optimistic, especially for AoF images. The split was not tightened to distance $\le 8$ because of compute time.

---

## 6. Dataset Limitations

1. **Single Dataset:** D-Fire represents a single collection source; out-of-domain performance on other geographic regions remains unverified.
2. **Still Images:** Composed of static crops; continuous temporal streams are not included.
3. **pHash-Based Grouping:** Grouping used 64-bit DCT perceptual hashing ($d \le 4$).
4. **Residual Near-Duplicates:** As noted in Section 5, 36.8% of val and 26.5% of test images share a distance 6–8 neighbor in train.
5. **No External Test Set:** Not evaluated on independent fire datasets (such as FLAME or WildfireDB).
6. **Smoke Annotation Ambiguity:** Visual ambiguity between semi-transparent smoke and mountain haze introduces potential label noise.
7. **No Distant Plume Claims:** Annotations focus on perceptible hazard regions; no claims are made regarding very early or distant fires.

---

## 7. Ethical Guidelines & Surveillance Safeguards

* **Human Privacy:** Images exclusively depict uninhabited forested terrain, controlled fire burns, and atmospheric views. No identifiable human faces, license plates, or private residences are captured.
* **Environmental Impact:** Designed strictly for early disaster intervention, wildland conservation, and reducing wildfire destruction.

---

## 8. Data Governance

1. **Dataset Redistribution License:**
   * **Status:** External redistribution license not formally specified.
   * **Details:** The original D-Fire research paper (*Neural Computing and Applications*, Springer, 2022) by de Venâncio et al. and the authors' official GitHub repository do not bundle an explicit standard open-source license file (e.g., MIT, Apache-2.0, or CC-BY-4.0).
   * **Protocol:** The dataset is treated under non-commercial academic fair-use terms, strictly for use in Deep Learning PBL.

2. **Raw Video Stream Availability:**
   * **Status:** Continuous video recording availability unverified.
   * **Details:** The public release of D-Fire comprises 21,527 extracted static frames (`.jpg`). The raw, continuous uncompressed `.mp4` video recordings from the *Apaga-o-Fogo* camera towers in Brazil are not hosted in the public release.
   * **Protocol:** Phase I evaluates mathematical sliding-window persistence ($k$-of-$N$) on simulated frame sequences and automated unit tests. Validation on continuous real-world video streams is planned for Phase II, subject to obtaining raw stream recordings from the original dataset authors.
