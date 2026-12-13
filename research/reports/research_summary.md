# ASL-Fusion Automated Research Summary

## 1. Historical Pangram Audit
- Combined micro-CER: **5.43%** ($1-\text{CER}$ = **94.57%**), Exact trial matches: **4/20** (20.0%).
- Historical 96.08% claim status: `UNVERIFIED_HISTORICAL_CLAIM_DISCREPANCY_FOUND`.

## 2. Legacy Dataset Forensic Audit
- Images: **2849** across **26** classes (min 88, max 192).
- Per-image participant IDs: `False`.
- Dynamic J/Z recordings: `False`.

## 3. Ablation Suite

| id | name | status | params | top1_accuracy | balanced_accuracy | macro_f1 | ece_calibrated | batch_infer_ms_per_sample | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Original Historical Model (sign_model.h5, legacy [0,1]) | COMPLETE_ON_LEGACY_PROTOCOL_A | 2597722.0 | 0.96729 | 0.966196 | 0.965284 | 0.019102 | 24.841 | Evaluated on Protocol A (leakage-prone) legacy 26-class test split. |
| A1 | Full-Frame Visual Classifier | BLOCKED_NO_FULL_FRAMES | -- | -- | -- | -- | -- | -- | Legacy Data/ contains pre-cropped 300x300 images only; full webcam frames not preserved. |
| A2 | Fixed-Padding ROI Visual Classifier (MobileNetV2 ImageNet, 24-class) | COMPLETE_ON_LEGACY_PROTOCOL_A | 2597208.0 | 0.949875 | 0.945312 | 0.946763 | 0.036967 | -- | Experiment ID: baseline_mobilenet_v2_seed42_20261213_091338. |
| A3 | Adaptive ROI Visual Classifier | BLOCKED_NO_FULL_FRAMES | -- | -- | -- | -- | -- | -- | Requires uncropped full frames. |
| A4 | Geometry-Only Classifier (21 Landmarks MLP) | BLOCKED_NO_CLEAN_LANDMARKS | -- | -- | -- | -- | -- | -- | Legacy Data/ landmark re-detection rate is 0.49% (14/2849) due to tight crops + overlays. |
| A5 | Simple Visual-Geometric Concatenation | BLOCKED_NO_CLEAN_LANDMARKS | -- | -- | -- | -- | -- | -- | Requires paired clean ROI + 21 landmarks. |
| A6 | Fixed-Weight Fusion (alpha=0.5) | BLOCKED_NO_CLEAN_LANDMARKS | -- | -- | -- | -- | -- | -- | Requires paired clean ROI + 21 landmarks. |
| A7 | Learned Gating Without Quality Features | BLOCKED_NO_CLEAN_LANDMARKS | -- | -- | -- | -- | -- | -- | Requires paired clean ROI + 21 landmarks. |
| A8 | Reliability-Gated Fusion (with quality features q) | BLOCKED_NO_CLEAN_LANDMARKS | -- | -- | -- | -- | -- | -- | Requires paired clean ROI + 21 landmarks. |
| A9 | Reliability-Gated Fusion + Fixed Temporal Filtering | PENDING_SEQUENCES | -- | -- | -- | -- | -- | -- | Requires recorded continuous fingerspelling sequences. |
| A10 | Reliability-Gated Fusion + Adaptive Temporal Decoding | PENDING_SEQUENCES | -- | -- | -- | -- | -- | -- | Requires recorded continuous fingerspelling sequences. |
| A11 | Complete System + Trained Motion Recognition (J/Z) | PENDING_DYNAMIC_RECORDINGS | -- | -- | -- | -- | -- | -- | Requires dynamic J/Z landmark sequences. |
