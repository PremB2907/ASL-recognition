# Experiments Registry (`ASL-Fusion`)

| Experiment | Script | Protocol | Status | Notes |
|---|---|---|---|---|
| Historical Pangram Audit | `scripts/audit_pangram.py` | 20 trials, 700 chars | `COMPLETE` | Micro-CER 5.43% (94.57% 1-CER) vs. unverified 96.08% claim |
| Legacy Dataset Audit | `scripts/audit_dataset.py` | All 2,849 images | `COMPLETE` | 0.0798s median interval, 44,632 near-dups, baked-in overlays |
| Landmark Re-Detection | `scripts/extract_landmarks.py` | MediaPipe Tasks | `COMPLETE` | 14/2,849 (0.49%) detected on legacy crops |
| Split Leakage Validation | `dataset/generate_splits.py` | Protocols A, B, C | `COMPLETE` | Protocol A leaks 18,145 pairs; Protocol B 18/26 classes <3 groups |
| Ablation A0 (Legacy Model) | `experiments/run_ablation.py` | Protocol A | `RUNNING / COMPLETE` | Evaluates preserved `sign_model.h5` |
| Ablation A2 (MobileNetV2 ImageNet) | `experiments/run_ablation.py` | Protocol A (24-class) | `RUNNING / COMPLETE` | Controlled ImageNet preprocessing |
| Ablations A1, A3–A8 | `experiments/run_ablation.py` | Clean Raw + Landmarks | `BLOCKED` | Requires uncropped full frames & clean landmarks |
| Ablations A9–A11 | `experiments/run_ablation.py` | Sequences + J/Z | `PENDING` | Requires continuous & dynamic J/Z recordings |
| Synthetic Stress Tests | `experiments/evaluate_robustness.py` | Protocol A Test | `RUNNING / COMPLETE` | Brightness, contrast, blur, JPEG, occlusion |
| Real-World Condition Eval | `experiments/evaluate_robustness.py` | Multi-participant | `PENDING HUMAN DATA COLLECTION` | Requires `research_data/` recordings |
| Hardware Benchmarks | `experiments/benchmark_*.py` | Batch=1, CPU & RTX 2050 | `COMPLETE` | CPU 2926.97 ms (0.34 FPS); GPU 9.33 ms (107.18 FPS) |

