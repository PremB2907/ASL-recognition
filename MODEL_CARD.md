# Model Card: ASL-Recognition Legacy Baseline & ASL-Fusion Architecture

## 1. Legacy Model (`sign_model.h5`)
- **Architecture:** MobileNetV2 (ImageNet weights) + GlobalAveragePooling2D + BatchNorm + Dense(256, ReLU) + Dropout(0.35) + Dense(26, Softmax).
- **Input:** `300x300x3` RGB scaled to `[0, 1]` (note: deviates from MobileNetV2's ImageNet `[-1, 1]` convention).
- **Intended Scope:** Historical baseline comparison only. Not validated for signer-independent generalization or dynamic J/Z motion.

## 2. Proposed ASL-Fusion Architecture
- **Visual Branch:** Configurable backbone (`mobilenet_v2`, `mobilenet_v3_small`, `efficientnet_v2_b0`, `custom_cnn`) with architecture-specific preprocessing on adaptive ROI crops (`core/adaptive_roi.py`).
- **Geometry Branch:** 154-D orientation-preserving 21-landmark feature vector (`core/landmark_features.py`) encoded by a lightweight MLP (`models/landmark_encoder.py`).
- **Reliability-Gated Fusion:** `g = sigmoid(W * concat(z_visual, z_geometry, q) + b)` conditioned on 7 observable quality indicators (`sharpness, brightness, contrast, hand_visibility, landmark_available, landmark_stability, out_of_frame_ratio`) with modality dropout (`models/adaptive_fusion.py`).
- **Temporal & Motion Decoding:** Unified state-machine `AdaptiveTemporalDecoder` (`core/temporal_decoder.py`); GRU motion encoder (`models/motion_encoder.py`) disabled until dynamic J/Z sequences are collected.

