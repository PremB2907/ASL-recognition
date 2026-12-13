# Legacy Dataset Forensic Audit (`Data/`)

## 1. Provenance & Attribution
- **Original Collectors:** Prem Sudesh Baraskar and Manthan Anil Warandekar.
- **Participant Attribution:** Per-image participant identifiers are **not available** in `Data/` (`UNAVAILABLE_LEGACY`). Signer-independent evaluation cannot be claimed on `Data/`.
- **Dynamic J/Z Recordings:** **None.** `Data/J` and `Data/Z` contain static isolated images only.

## 2. Structural & Quality Summary
- **Total Files / Readable Images:** 2,849 / 2,849 (0 corrupted, 0 unreadable)
- **Classes:** 26 (`A`–`Z`)
- **Class Counts:** min = 88 (`C`, `X`), max = 192 (`N`), mean = 109.58, std = 25.10, imbalance ratio = 2.18×
- **Format & Dimensions:** 100% JPEG, `300x300`, 3-channel RGB/BGR
- **Image Intensity & Quality:**
  - Mean brightness: 179.36 (std 26.28)
  - Mean contrast (std): 64.61
  - Median sharpness (Laplacian variance): 789.82
  - Mean near-white canvas ratio ($\ge 250$): 36.74% (from `preprocess_hand_crop` padding)

## 3. Critical Integrity & Distribution-Shift Findings
1. **Baked-in MediaPipe Overlays (Training–Inference Distribution Shift):**
   Visual inspection of `Data/A/` and `Data/J/` confirms that `datacollection.py` called `detector.findHands(img, draw=True)` *before* cropping, baking red landmark dots, white skeleton lines, and a magenta bounding box into the training images. In contrast, live inference (`app.py`, `draw=False`) operates on clean images.
2. **Temporal Burst Correlation:**
   All 2,849 filenames contain epoch timestamps (`Image_<timestamp>.jpg`). Within-class consecutive intervals have a **median of 0.0798 s (79.8 ms)**; **94.86%** of pairs are $\le 0.5$ s apart and **97.98%** are $\le 1.0$ s apart.
3. **Near-Duplicate Contamination & Leakage:**
   - Exact binary/pixel duplicates: 0
   - Perceptual near-duplicates (dHash Hamming $\le 6$, SSIM $\ge 0.90$ or Hamming $\le 2$): **44,632 pairs** (5,955 cross-class due to shared white canvas and similar hand silhouettes).
   - Under a naive image-level split (Protocol A, seed 42), **18,145 same-class near-duplicate pairs cross train/val/test splits**.
4. **Capture-Group Split Feasibility (Protocol B):**
   Grouping by temporal proximity ($\le 1.0$ s) + same-class near-duplicate connected components yields **66 capture groups** across 26 classes. **18 classes have $< 3$ capture groups** (7 classes—`B, D, G, H, I, V, W`—consist of a single continuous burst). Thus, a full 26-class train/val/test split without temporal leakage is **infeasible on `Data/` alone**.
5. **Landmark Re-Detection Failure on Legacy Crops:**
   Running MediaPipe Tasks `HandLandmarker` (`hand_landmarker.task`) on `Data/` succeeds on only **14 / 2,849 images (0.49%)**, because the images are tight white-padded crops with baked-in skeleton overlays rather than raw full webcam frames. Consequently, geometry-only and visual-geometric fusion experiments are **BLOCKED** on `Data/` until clean raw-frame + landmark recordings are collected.

## 4. Generated Evidence Files
- `dataset_summary.json`, `class_distribution.csv`, `image_manifest.csv`
- `exact_duplicates.csv`, `near_duplicates.csv`
- `timestamp_statistics.json`, `capture_groups.csv`
- `landmark_quality.csv`, `legacy_landmarks.npz`
- `class_distribution.png`, `capture_interval_distribution.png`, `brightness_distribution.png`, `image_quality_summary.png`

