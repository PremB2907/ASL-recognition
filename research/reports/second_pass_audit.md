# Second-Pass Scientific & Engineering Audit Report

## 1. Historical Pangram Verification
- Independently re-verified all 20 trials (60 segments, 700 reference characters) in [transcriptions.csv](file:///home/prem/Prem%20Projects/ASL%20recognition/research/evidence/pangram/transcriptions.csv) against rendered PNG screenshots.
- **Confirmed:** 37 substitutions + 1 insertion (`THEQUICKBRVVON` vs `THEQUICKBROWN` in `device_a` TEST 10, edit distance 3) = **38 edit operations**, **5.43% micro-CER**, **94.57%** $1-\text{CER}$, **20.0%** (4/20) exact trial match rate.
- **Ambiguity Note:** Screenshots are high-contrast OpenCV text renders (`Word: ...`); no characters are visually illegible, though `device_a` TEST 10 (`THEQUICKBRVVON`) introduces alignment ambiguity between `<INS>->V, <INS>->V, D(W)` and `O->V, W->V, <INS>->O` (both edit distance 3).

## 2. Dataset, Leakage & Checkpoint Provenance
- Corrected min/max class prose (`D`=88, `C`=192) in `dataset_audit.md` and `DATASET_CARD.md`.
- Documented near-duplicate SSIM vs dHash breakdown and controlled landmark diagnostic in [dataset_quality_verification.md](file:///home/prem/Prem%20Projects/ASL%20recognition/research/reports/dataset_quality_verification.md).
- **Checkpoint Provenance (`sign_model.h5`):** `sign_model.h5` was originally trained with `train_model.py`'s unseeded `validation_split=0.2` and has no recorded split manifest. Evaluating it on `split_protocol_a_seed42.csv` is therefore explicitly labelled **`POTENTIALLY_CONTAMINATED_UNKNOWN_TRAINING_SPLIT`** in [results/ablation/metrics.csv](file:///home/prem/Prem%20Projects/ASL%20recognition/results/ablation/metrics.csv).
- **Class-Space Parity:** 26-class `A0` is explicitly marked as not directly comparable to 24-class `A2`.

## 3. Smoke-Test Isolation & Data Collection Readiness
- Smoke-test checkpoints are isolated under `checkpoints/smoke/` and `results/smoke_runs/`, and `SharedModelRunner` (`core/recognition_pipeline.py`) raises `ValueError` if a smoke-test checkpoint or `.meta.json` (`smoke_test: true`) is passed.
- Created unified interactive collection dashboard [dataset/collection_dashboard.py](file:///home/prem/Prem%20Projects/ASL%20recognition/dataset/collection_dashboard.py) and [human_collection_checklist.md](file:///home/prem/Prem%20Projects/ASL%20recognition/research/protocols/human_collection_checklist.md).

## 4. Literature & DOI Verification
- Verified arXiv DOIs and workshop/conference venues for Zhang et al. (2020, `10.48550/arXiv.2006.10214`), Arevalo et al. (2017, `10.48550/arXiv.1702.01992`), and Shi et al. (2018, `10.48550/arXiv.1810.11438`) in [related_work.csv](file:///home/prem/Prem%20Projects/ASL%20recognition/research/literature/related_work.csv) and [verified_references.bib](file:///home/prem/Prem%20Projects/ASL%20recognition/research/literature/verified_references.bib).

