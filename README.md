# ASL-Fusion: Research Framework for Real-Time ASL Fingerspelling

> **Working Research Name:** ASL-Fusion  
> **Provisional Title:** *ASL-Fusion: Reliability-Gated Spatial and Landmark Feature Fusion with Motion-Aware Temporal Decoding for Real-Time American Sign Language Fingerspelling*  
> **Status:** See [`RESEARCH_STATUS.md`](RESEARCH_STATUS.md) for exact completion, blocked, and pending human data collection status.

## Key Capabilities & Scientific Rigor
- **Preserved Legacy Baseline:** Original `Data/`, `sign_model.h5`, and `research/legacy/source/` are preserved unmodified (`legacy-baseline` git tag, SHA-256 verified).
- **Forensic Audits:** Independent Levenshtein audit of 20 historical pangram trials (`research/evidence/pangram/verification_report.md`) and 2,849 legacy images (`research/evidence/dataset/dataset_audit.md`).
- **Leakage-Aware Splitting:** Capture-group (Protocol B) and participant-disjoint (Protocol C) splitting with automated leakage validation (`dataset/validate_splits.py`).
- **Modular ASL-Fusion Architecture:** Adaptive ROI (`core/adaptive_roi.py`), 154-D orientation-preserving landmark features (`core/landmark_features.py`), reliability-gated multimodal fusion (`models/adaptive_fusion.py`), and unified state-machine temporal decoder (`core/temporal_decoder.py`).
- **Scope Separation:** 24-class static alphabet recognition (Mode A) is strictly separated from dynamic `J`/`Z` motion recognition (Mode B, disabled until dynamic sequences are collected).

## Quickstart
```bash
bash scripts/setup_environment.sh
make test
make serve
```
See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) and [`EXPERIMENTS.md`](EXPERIMENTS.md) for full reproduction commands.
