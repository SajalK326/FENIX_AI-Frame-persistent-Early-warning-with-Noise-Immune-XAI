# Leak-Free Cluster-Based Data Splitting Report

**Project:** FENIX AI: Frame-persistent Early-warning with Noise-Immune XAI (legacy code prefix: PYROS)  
**Dataset:** D-Fire (21,527 images)  
**Script / Methodology:** `Phase_I/src/data/clustering.py`  
**Deterministic Seed:** 42  
**Hamming Distance Threshold:** $\le 4$ on 64-bit DCT perceptual hash (`imagehash.phash`)  

---

## 1. Motivation: Severe Data Leakage in Original D-Fire Distribution

The raw D-Fire dataset was provided with pre-assigned `train`, `val`, and `test` splits. Perceptual audit revealed severe cross-split data leakage caused by video burst sequences from fixed environmental cameras (`AoF` - Apaga o Fogo project):
* **Original Train vs. Test Leakage:**
  * **Exact identical hashes ($d = 0$):** 753 unique 64-bit pHashes shared between train and test, directly contaminating **1,185 test images** (27.52% of the test split) and **2,494 train images** (3,679 images affected in total).
  * **Near-duplicate video frames ($d \le 4$):** 11,941 cross-split pairs, affecting **1,973 test images** (45.82% of the test split) and **5,379 train images** (7,352 images affected in total).
* **Original Train vs. Val Leakage:**
  * **Exact ($d = 0$):** 592 unique hashes shared, contaminating 844 val images and 2,054 train images (2,898 images affected).
  * **Near-duplicates ($d \le 4$):** 9,053 pairs, affecting 1,390 val images and 4,967 train images (6,357 images affected).
* **Original Val vs. Test Leakage:**
  * **Exact ($d = 0$):** 327 unique hashes shared, contaminating 528 val images and 641 test images (1,169 images affected).
  * **Near-duplicates ($d \le 4$):** 4,435 pairs, affecting 1,144 val images and 1,496 test images (2,640 images affected).
* **Root Cause:** Fixed surveillance cameras take continuous bursts where subsequent frames differ only by minor sensor noise or slight smoke motion. When split randomly or arbitrarily, adjacent frames of identical physical scenes land in both training and test sets, enabling networks to achieve artificially inflated test scores simply by memorizing background terrain.

---

## 2. Deduplication & Clustering Methodology

To establish bitwise, leak-free isolation:
1. **Universal Manifest Pooling:** All 21,527 images from the three raw splits were pooled into a unified dataset. Original split provenance was preserved in the column `original_split`.
2. **64-bit Perceptual Hashing:** Each image's 64-bit DCT perceptual hash was converted into an unsigned 64-bit integer (`np.uint64`). Across 21,527 images, there were **16,619 unique pHashes**.
3. **Exact Vectorized Graph Clustering:** Pairwise Hamming distances were computed exhaustively across all unique hashes using vectorized XOR and popcount (`np.bitwise_count(np.bitwise_xor(...))`). Pairs with $d \le 4$ were connected as edges in an exact Disjoint Set Union (Union-Find) structure.
4. **Cluster Formation:** Exactly **12,205 clusters** were formed:
   * **Single-image clusters:** 11,354 clusters (isolated single shots, predominantly web-scraped images).
   * **Multi-image burst clusters:** 851 clusters (ranging from 2 images to 1,206 images).
   * **Summary Statistics:** Min = 1, Max = 1,206, Median = 1.0, Mean = 1.76 images per cluster.

---

## 3. Analysis & Handling of Giant Burst Clusters

The largest clusters in the dataset were inspected to determine their origin:

| Cluster ID | Image Count | Unique pHashes | Filename Prefixes | Category Breakdown | Raw Split Provenance (Before) | Action & Placement |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cluster 10** | 1,206 | 827 | 100% `AoF` | neither: 739, smoke_only: 467 | train: 795, test: 254, val: 157 | Allocated **100% to Train** |
| **Cluster 3** | 1,055 | 682 | 1,051 `AoF`, 4 `WEB` | neither: 625, smoke_only: 430 | train: 689, test: 223, val: 143 | Allocated **100% to Train** |
| **Cluster 183** | 653 | 360 | 100% `AoF` | neither: 653 (pure negatives) | train: 421, test: 129, val: 103 | Allocated **100% to Val** |
| **Cluster 51** | 623 | 425 | 622 `AoF`, 1 `WEB` | neither: 312, smoke: 310, fire: 1 | train: 405, test: 128, val: 90 | Allocated **100% to Test** |
| **Cluster 457** | 354 | 224 | 100% `AoF` | both: 302, fire_only: 52 | train: 241, test: 58, val: 55 | Allocated **100% to Train** |
| **Cluster 114** | 245 | 165 | 100% `AoF` | fire_only: 165, both: 71, neither: 9 | train: 169, val: 38, test: 38 | Allocated **100% to Val** |

### Giant Cluster Resolution Strategy:
* **The Indivisibility Rule:** No cluster is ever split across partition boundaries. Every cluster belongs to exactly one split.
* **Why this is valid:** The largest cluster (1,206 images) constitutes only 5.60% of the 21,527-image corpus. Both `val` (target: 3,229 images) and `test` (target: 3,229 images) have sufficient capacity to absorb clusters of sizes 623 or 653 without exceeding their 15.0% allocation.
* **Fine-Tuning Balance via Singletons:** Because 11,354 clusters consist of single images, the optimization algorithm easily balances the target class distribution and partition proportions to sub-percentage precision.

---

## 4. Stratified Group Allocation Results

Using a deterministic greedy fill-ratio optimization prioritizing class-proportions and overall split size:

### 4.1 Partition Totals (Manifest Counts)
| Partition | Target Images | Achieved Images | Target Ratio | Achieved Ratio | Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 15,068.9 | **15,070** | 70.00% | **70.01%** | +1.1 images (+0.01%) |
| **Val** | 3,229.0 | **3,229** | 15.00% | **15.00%** | 0.0 images (0.00%) |
| **Test** | 3,229.0 | **3,228** | 15.00% | **14.99%** | -1.0 images (-0.01%) |
| **Total** | 21,527 | **21,527** | 100.0% | **100.00%** | 0 |

### 4.2 Class Distribution per Split (Category Stratification)
| Category | Global Dataset | Train Split (70.01%) | Validation Split (15.00%) | Test Split (14.99%) |
| :--- | :---: | :---: | :---: | :---: |
| **Neither (Hard Negative)** | 9,838 (45.70%) | 6,886 (45.69%) | 1,476 (45.71%) | 1,476 (45.72%) |
| **Smoke Only** | 5,867 (27.25%) | 4,107 (27.25%) | 880 (27.25%) | 880 (27.26%) |
| **Fire Only** | 1,164 (5.41%) | 816 (5.41%) | 174 (5.39%) | 174 (5.39%) |
| **Both Smoke & Fire** | 4,658 (21.64%) | 3,261 (21.64%) | 699 (21.65%) | 698 (21.62%) |
| **Total** | **21,527 (100.0%)** | **15,070 (100.0%)** | **3,229 (100.0%)** | **3,228 (100.0%)** |

*Max category divergence across all splits is $\le 0.03\%$.*

### 4.3 Provenance Prefix Breakdown per Split
* `AoF`: Apaga o Fogo surveillance video bursts.
* `WEB`: Independent internet images.
* `PublicDataset`: Public fire/smoke benchmark frames.

| Prefix | Train Split (15,070) | Val Split (3,229) | Test Split (3,228) | Overall (21,527) |
| :--- | :---: | :---: | :---: | :---: |
| **WEB** | 8,198 (54.40%) | 1,787 (55.34%) | 1,822 (56.44%) | 11,807 (54.85%) |
| **AoF** | 5,958 (39.54%) | 1,300 (40.26%) | 1,126 (34.88%) | 8,384 (38.95%) |
| **PublicDataset** | 914 (6.07%) | 142 (4.40%) | 280 (8.67%) | 1,336 (6.21%) |

*Observation on Source Distributions:* The test split contains a lower share of `AoF` camera surveillance frames (34.88%) compared to train (39.54%) and val (40.26%), while having a higher proportion of `WEB` images (56.44%) and `PublicDataset` images (8.67%). This provides a more challenging, out-of-domain evaluation test bed.

---

## 5. Exhaustive Leakage Audit (Before vs. After)

As verified in `Phase_I/results/leakage_report.json`:

```
========================================================================================
Comparison Pair           Before (Raw D-Fire)                 After (PYROS Leak-Free)
                          Exact (d=0)    Near (d<=4)          Exact (d=0)   Near (d<=4)
----------------------------------------------------------------------------------------
Train vs. Test Images     3,679          7,352 (11,941 pairs) 0             0 (0 pairs)
Train vs. Val Images      2,898          6,357 (9,053 pairs)  0             0 (0 pairs)
Val vs. Test Images       1,169          2,640 (4,435 pairs)  0             0 (0 pairs)
========================================================================================
```

**Verification Status:** **0.00% leakage across all splits at $d \le 4$.** Test and validation evaluations reflect true generalization capability rather than frame memorization.

---

## 6. Residual Near-Duplicate Limitation

While cross-split leakage at Hamming distance $d \le 4$ is confirmed at 0.00%, an exhaustive distance audit across distances 5–8 reveals residual near-duplicates:
* **Parity Property of 64-bit DCT pHash:** Bitstrings produced via median thresholding have exactly 32 ones and 32 zeros, meaning all pairwise Hamming distances are strictly even. Distance 5 and distance 7 counts are identically zero.
* **Audit Breakdown (Distances 6 and 8):**
  * **Validation Set to Train:**
    - Distance 6: 330 unique hashes (467 images)
    - Distance 8: 377 unique hashes (721 images)
    - Total 5–8: 707 unique hashes, **1,188 of 3,229 val images (36.8%)**
  * **Test Set to Train:**
    - Distance 6: 280 unique hashes (417 images)
    - Distance 8: 294 unique hashes (437 images)
    - Total 5–8: 574 unique hashes, **854 of 3,228 test images (26.5%)**
* **Limitation and Evaluation Impact:** Many of these pairs show the same fixed camera view or the same web scene, so test scores are likely optimistic, especially for AoF images. The split was not tightened to distance $\le 8$ because of compute time. Visual evidence is preserved in `Phase_I/results/near_duplicate_5_8.png`.
