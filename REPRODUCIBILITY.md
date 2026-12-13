# Reproducibility Guide

## 1. Environment Setup (Ubuntu Linux + Isolated Virtualenv)
```bash
bash scripts/setup_environment.sh
./venv/bin/python scripts/check_environment.py
```
This never modifies system Python or NVIDIA drivers.

## 2. Reproducing Forensic Audits
```bash
make audit-pangram       # Audits 20 historical trials (700 chars) in research/evidence/pangram/
make audit-dataset       # Audits all 2,849 images, near-duplicates, and capture intervals
make extract-landmarks   # Extracts MediaPipe Tasks landmarks on Data/
make splits              # Builds immutable manifest, capture groups, and validates Protocols A/B/C
```

## 3. Reproducing Benchmarks & Ablations
```bash
make benchmark-cpu       # Isolated CPU-only batch-size-1 benchmark (CUDA_VISIBLE_DEVICES="")
make benchmark-gpu       # GPU-synchronized batch-size-1 benchmark
make benchmark-pipeline  # End-to-end stage-by-stage & Flask round-trip benchmarks
make ablation            # Runs feasible ablations (A0, A2) and records exact blockers for A1, A3-A11
make robustness          # Runs clearly labelled synthetic stress tests on held-out test set
make test                # Runs pytest unit test suite
```

