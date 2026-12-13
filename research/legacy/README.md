# Legacy Baseline Preservation

This directory preserves the original `ASL-recognition` repository state prior to the ASL-Fusion research transformation.

## Baseline Git State
- **Commit SHA:** `4cbaa7521c81c5120886a1968297944e7aa90b82`
- **Git Tag:** `legacy-baseline`
- **Branch:** `main`

## Preserved Artifacts
- `source/`: Exact copies of all original Python, HTML, JSON, and Markdown source files.
- `artifact_checksums.sha256`: SHA-256 checksums of `sign_model.h5`, `hand_landmarker.task`, `labels.json`, and all original source files.
- `baseline_manifest.json`: Structured manifest of the baseline repository state.

## Integrity Guarantees
1. The original `Data/` directory is preserved unmodified in place.
2. The original `sign_model.h5` weights are preserved unmodified in place.
3. All new experiments, checkpoints, and datasets are stored in separate directories.

