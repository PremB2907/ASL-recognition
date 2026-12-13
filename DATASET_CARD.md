# Dataset Card: ASL-Recognition Legacy Dataset (`Data/`) & ASL-Fusion Collection Protocol

## 1. Legacy Dataset (`Data/`) Summary
- **Total Images:** 2,849 readable `300x300` 3-channel JPEG images across 26 classes (`A`–`Z`).
- **Class Balance:** Min 88 (`C`, `X`), Max 192 (`N`), Mean 109.58, Std 25.10 (Imbalance Ratio: 2.18×).
- **Original Collectors:** Prem Sudesh Baraskar, Manthan Anil Warandekar.
- **Per-Image Participant IDs:** Unavailable (`UNAVAILABLE_LEGACY`).

## 2. Forensic Audit & Known Limitations
- **Baked-in Annotation Overlays:** `datacollection.py` drew MediaPipe landmark dots, skeleton lines, and bounding boxes onto images *before* saving to `Data/`, whereas live inference (`app.py`) uses clean images.
- **Temporal Burst Correlation:** Median within-class capture interval is **0.0798 s**; 97.98% of consecutive pairs are $\le 1.0$ s apart. **44,632** perceptual near-duplicate pairs exist.
- **Leakage Impact:** Naive image-level splitting (Protocol A) leaks **18,145** same-class near-duplicate pairs across splits. Under leakage-reduced capture-group splitting (Protocol B), **18 of 26 classes** have $< 3$ capture groups (7 classes have only 1 group).
- **Landmark Re-Detection:** MediaPipe Tasks `HandLandmarker` detects landmarks on only **14 / 2,849 (0.49%)** legacy crops due to tight cropping and baked-in overlays.
- **Static J/Z Only:** `Data/J` and `Data/Z` are static poses; no dynamic motion sequences exist.

## 3. New Research Collection (`research_data/`, `PENDING HUMAN DATA COLLECTION`)
- Proposed target: 15–20 consented participants using `dataset/collect_static.py`, `dataset/collect_dynamic.py`, and `dataset/collect_sequences.py` with clean raw frames, clean ROI crops, 21-point landmarks, and full environmental metadata.

