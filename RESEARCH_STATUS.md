# ASL-Fusion Research Status

**Working Name:** ASL-Fusion  
**Provisional Title:** *ASL-Fusion: Reliability-Gated Spatial and Landmark Feature Fusion with Motion-Aware Temporal Decoding for Real-Time American Sign Language Fingerspelling*  
**Baseline Commit:** `4cbaa7521c81c5120886a1968297944e7aa90b82` (tagged `legacy-baseline`)

## Status Matrix

| Component / Experiment | Status | Verified Summary & Evidence |
|---|---|---|
| Legacy Baseline Preservation | `COMPLETE` | Preserved `Data/`, `sign_model.h5`, `hand_landmarker.task`, and `research/legacy/source/` with SHA-256 checksums (`research/legacy/artifact_checksums.sha256`). |
| Historical Pangram PDF Import & Audit | `COMPLETE` | Both PDFs copied & SHA-256 verified (`research/evidence/pangram/`). 20 trials / 700 ref chars audited: combined micro-CER **5.43%** (94.57% 1-CER), exact trial match **4/20 (20.0%)**, vs. unverified historical 96.08% claim (`verification_report.md`). |
| Legacy Dataset Forensic Audit (`Data/`) | `COMPLETE` | 2,849 readable 300×300 JPEGs across 26 classes; 0.0798s median interval; 44,632 near-duplicate pairs; baked-in MediaPipe overlays; **0.49%** (14/2,849) landmark re-detection (`research/evidence/dataset/dataset_audit.md`). |
| Leakage-Aware Split Infrastructure | `COMPLETE` | Protocols A, B, C implemented & validated (`dataset/generate_splits.py`, `validate_splits.py`). Protocol A leaks 18,145 same-class near-dups; Protocol B has 0 leakage but 18/26 classes have $<3$ groups (`split_feasibility_seed42.json`). |
| Literature Review & Novelty Verification | `COMPLETE` (10 DOIs Verified) | Framework, related-work matrix, and novelty critique (`research/literature/`). Verified 10 DOIs/venues including Sandler et al. (2018), Howard et al. (2019), Tan & Le (2021), Zhang et al. (2020), Arevalo et al. (2017), Shi et al. (2018), Jiang et al. (2021), Sundar & Bagyammal (2022), GSR-Fusion (2025), and Sensors (2026). |
| New Multi-Participant Data Collection | `PENDING HUMAN DATA COLLECTION` | Unified browser dashboard (`dataset/collection_dashboard.py`), Pilot/Full profiles (`configs/collection_profiles.yaml`), preflight validator (`make validate-new-dataset`), and `human_collection_checklist.md` ready. |
| Ablation A0 (Legacy `sign_model.h5`, 26-class, Protocol A) | `POTENTIALLY_CONTAMINATED_UNKNOWN_TRAINING_SPLIT` | Top-1 **96.73%**, Balanced Acc **96.62%**, Macro-F1 **96.53%**, Calibrated ECE **0.0191** (`results/ablation/metrics.csv`). Unknown original training split; not directly comparable to 24-class A2. |
| Ablation A2 (MobileNetV2 ImageNet, 24-class, Protocol A) | `COMPLETE` (Legacy Protocol A, 24-class) | Top-1 **94.99%**, Balanced Acc **94.53%**, Macro-F1 **94.68%**, Calibrated ECE **0.0370** (`results/ablation/metrics.csv`). |
| Ablations A1, A3–A8 (Full-Frame / Geometry / Fusion) | `BLOCKED` | Blocked on legacy `Data/` due to missing uncropped full frames and 0.49% landmark re-detection rate. |
| Ablations A9–A11 (Temporal Decoding & Dynamic J/Z) | `PENDING HUMAN DATA COLLECTION` | Requires continuous fingerspelling sequences and dynamic J/Z recordings. |
| Synthetic Stress Test Robustness | `COMPLETE` | `sign_model.h5` on Protocol A test split: clean 96.73%, low brightness 97.90%, high brightness 92.76%, blur k5 95.33%, JPEG Q20 90.42%, 20% center occlusion 89.49% (`results/robustness/synthetic_stress_tests.csv`). |
| Real-World Condition Evaluation | `PENDING HUMAN DATA COLLECTION` | Requires newly collected multi-lighting/background/participant recordings. |
| Hardware & Pipeline Benchmarks | `COMPLETE` | 100-iter execution paths: CPU `@tf.function` 2078.01 ms vs **CPU TFLite XNNPACK 11.30 ms (88.51 FPS)**; GPU `@tf.function` **6.11 ms (163.78 FPS)**; TFLite parity **100.0% top-1 agreement** (`tflite_parity_legacy.json`); E2E pipeline: blank rejection **10.01 ms**, successful hand+CNN **25.96 ms (38.53 FPS)**. |
| Software Unit Tests (`pytest`) | `COMPLETE` | 23/23 unit tests passing (`tests/`), covering fusion modes, temporal decoder, calibration, smoke-test guards, dashboard rejection/progress, `validate_new_dataset`, and TFLite parity. |
| GitHub Integration | `PARTIALLY COMPLETE` | Commits prepared locally; push status verified at final step. |

