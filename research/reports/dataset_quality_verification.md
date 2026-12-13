# Dataset Quality & Landmark Failure Verification (`Data/`)

## 1. Exact Class-Wise Distribution Audit
Re-verifying [class_distribution.csv](file:///home/prem/Prem%20Projects/ASL%20recognition/research/evidence/dataset/class_distribution.csv) across all 2,849 readable `300x300` JPEG images:
- **Minimum Class:** `D` (**88** images, 3.09%)
- **Maximum Class:** `C` (**192** images, 6.74%)
- **Mean / Std:** 109.58 / 25.10 (Imbalance Ratio: **2.18×**)
*(Note: A prose error in the first-pass summary misstated the min/max class labels; this has been corrected in `dataset_audit.md` and `DATASET_CARD.md`.)*

## 2. Near-Duplicate Threshold & Pair Breakdown
Using `dhash_hamming <= 6 AND (ssim >= 0.90 OR dhash_hamming <= 2)` over 605,140 LSH candidate pairs:
- **Total Flagged Pairs:** **44,632** (38,677 same-class; 5,955 cross-class)
- **High-SSIM Pairs ($\text{SSIM} \ge 0.90$):** **10,473**
- **Moderate/High-SSIM Pairs ($\text{SSIM} \ge 0.85$):** **19,406** (100% same-class; 0 cross-class)
- **Low-Gradient dHash Collisions (`hd <= 2` with `SSIM < 0.90`):** **34,159** pairs (e.g., `D/Image_1738250699.3184323.jpg` vs `K/Image_1764950197.29988.jpg`, `hd=2`, `ssim=0.5008`, caused by shared white canvas borders with zero horizontal gradient).
- **Cross-Split Leakage under Protocol A (seed 42):** **18,145** same-class near-duplicate pairs cross train/val/test splits.

## 3. Controlled Landmark Detection Failure Investigation
Full-dataset MediaPipe Tasks `HandLandmarker` detection rate: **14 / 2,849 (0.49%)**.
Controlled diagnostic on a stratified 130-image subset (5 images/class):

| Diagnostic Configuration | Detected / 130 | Detection Rate |
|---|---:|---:|
| Baseline `300x300`, `min_conf=0.5` | 0 / 130 | 0.00% |
| Legacy `cvzone` `HandDetector`, `300x300`, `conf=0.5` | 0 / 130 | 0.00% |
| Low threshold `min_conf=0.1`, `300x300` | 9 / 130 | 6.92% |
| Padded onto `640x480` white canvas, `min_conf=0.5` | 0 / 130 | 0.00% |
| Padded onto `640x480` white canvas, `min_conf=0.1` | 1 / 130 | 0.77% |
| Padded `640x480`, `min_conf=0.1`, swapped RB channels | 0 / 130 | 0.00% |

**Conclusion:** Tight `300x300` cropping and high confidence thresholds are **not** the sole cause—padding to `640x480` and lowering `min_detection_confidence` to `0.1` still yields only 0.77% detection, confirming that the baked-in MediaPipe overlays (red dots, white skeleton lines, magenta bounding box) in `Data/` severely disrupt palm/hand detection.

