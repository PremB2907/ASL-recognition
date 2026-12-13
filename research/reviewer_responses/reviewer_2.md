# Response to Reviewer 2

1. **Insufficient Methodological Novelty & Traditional Architectures:**
   - *Action Taken:* Implemented modular visual backbones (`MobileNetV2`, `MobileNetV3-Small`, `EfficientNetV2-B0`, `CustomCNN`), a 154-D geometric MLP (`models/landmark_encoder.py`), reliability-gated fusion (`models/adaptive_fusion.py`), and GRU motion encoder (`models/motion_encoder.py`).
   - *Status:* `PARTIALLY COMPLETE` (code & tests complete; multimodal/dynamic training `PENDING HUMAN DATA COLLECTION`).

2. **Insufficient Dataset Construction & Experimental Protocol:**
   - *Action Taken:* Audited legacy `Data/`, audited all 20 historical pangram trials (700 chars; 5.43% micro-CER vs. unverified 96.08% claim), built capture-group (Protocol B) and participant-disjoint (Protocol C) splitting, and created consented multi-condition collection scripts.
   - *Status:* `COMPLETE` (audit & protocols); `PENDING HUMAN DATA COLLECTION` (new recordings).

3. **Dynamic ASL Gestures (J/Z) Inadequately Addressed:**
   - *Action Taken:* Explicitly disabled dynamic J/Z claims on static images; separated Mode A (24 static letters) from Mode B (26-letter dynamic); implemented `dataset/collect_dynamic.py`, `core/motion_buffer.py`, and `models/motion_encoder.py`.
   - *Status:* `PENDING HUMAN DATA COLLECTION` (dynamic J/Z sequences).

4. **No Ablation Study:**
   - *Action Taken:* Implemented 12-configuration ablation suite `experiments/run_ablation.py` (A0–A11) with transparent `BLOCKED`/`PENDING` reporting where legacy data lacks full frames or clean landmarks.
   - *Status:* `PARTIALLY COMPLETE`.

5. **Unverified 20 FPS Claim & Reproducibility:**
   - *Action Taken:* Built isolated CPU, GPU, pipeline, and Flask round-trip benchmarks, centralized YAML configs (`configs/*.yaml`), immutable manifests, SHA-256 checksums, and `REPRODUCIBILITY.md`.
   - *Status:* `COMPLETE`.

