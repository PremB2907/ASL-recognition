# Response to Reviewer 1

1. **Research Novelty (MediaPipe + MobileNet + temporal filtering is insufficient):**
   - *Action Taken:* We refactored the research contribution into `ASL-Fusion` (`models/adaptive_fusion.py`, `core/landmark_features.py`, `core/temporal_decoder.py`), introducing quality-conditioned reliability gating ($g = \sigma(W[z_v, z_g, q]+b)$) over observable image/landmark quality indicators $q$, orientation-preserving 154-D geometric features, and a unified state-machine temporal decoder.
   - *Status:* `PARTIALLY COMPLETE` (implementation and unit tests complete; experimental validation on clean multimodal data `PENDING HUMAN DATA COLLECTION`).

2. **Critical Literature Analysis:**
   - *Action Taken:* Created `research/literature/search_protocol.md`, `related_work.csv`, `novelty_matrix.md`, and `verified_references.bib` critically comparing prior multimodal gating (e.g., GMU) and fingerspelling benchmarks.
   - *Status:* `PENDING LITERATURE VERIFICATION` (DOI cross-checking required before final submission).

3. **Data Collection, Participants, Dataset Variations & Leakage Prevention:**
   - *Action Taken:* Conducted full forensic audit of all 2,849 images in `Data/` (`scripts/audit_dataset.py`, `detect_duplicates.py`, `analyze_capture_sessions.py`, `extract_landmarks.py`), discovering 0.0798 s median capture intervals, 44,632 near-duplicate pairs, baked-in MediaPipe overlays, and 0.49% landmark re-detection. Implemented Protocols A, B, and C (`dataset/generate_splits.py`, `validate_splits.py`) and new collection tools (`dataset/collect_static.py`, `collect_dynamic.py`, `collect_sequences.py`).
   - *Status:* `COMPLETE` (forensic audit & split infrastructure); `PENDING HUMAN DATA COLLECTION` (new multi-participant recordings).

4. **Environmental/User Evaluation & Individual Component Ablations:**
   - *Action Taken:* Implemented `experiments/run_ablation.py` (A0–A11) and `experiments/evaluate_robustness.py`. Executed A0, A2, and synthetic stress tests on legacy data; marked A1, A3–A11 and real-world conditions as `BLOCKED`/`PENDING` until uncropped, clean-landmark, and multi-condition recordings are collected.
   - *Status:* `PARTIALLY COMPLETE`.

5. **Inference Latency, FPS, Hardware Specs & Scope Distinction:**
   - *Action Taken:* Implemented `experiments/benchmark_cpu.py`, `benchmark_gpu.py`, `benchmark_pipeline.py`, `benchmark_browser.py`, and `scripts/check_environment.py`, and explicitly separated 24-class static alphabet recognition (Mode A) from dynamic J/Z fingerspelling (Mode B) and continuous sign language translation.
   - *Status:* `COMPLETE` (infrastructure & hardware benchmarks).

