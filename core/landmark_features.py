"""
Geometric feature extraction from 21 MediaPipe hand landmarks.
Preserves hand orientation (critical for ASL letters such as M/N/W/P/Q/G/H)
while normalizing translation (wrist-relative) and scale (palm size).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

# 20 anatomical bone connections: (parent_idx, child_idx)
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),# Ring
    (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
]

# 15 joint angle triplets: (a, b, c) -> angle at vertex b
JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),       # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),       # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12), # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),# Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20),# Pinky
]

FINGERTIPS = [4, 8, 12, 16, 20]

# Feature dimension:
# 21*3 (63) normalized coords + 20*3 (60) bone unit vectors + 15 joint cosines
# + 5 tip-to-wrist dists + 10 inter-tip dists + 1 handedness = 154
LANDMARK_FEATURE_DIM = 63 + 60 + 15 + 5 + 10 + 1


def extract_landmark_features(
    landmarks: Optional[np.ndarray],
    handedness: str = "Unknown",
) -> Tuple[np.ndarray, float]:
    """
    Extract a fixed-length 154-D geometric feature vector from (21, 3) landmarks.

    Returns:
        features: np.ndarray of shape (154,), float32
        available_flag: 1.0 if landmarks are valid, 0.0 if missing/NaN
    """
    if landmarks is None:
        return np.zeros(LANDMARK_FEATURE_DIM, dtype=np.float32), 0.0

    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
        return np.zeros(LANDMARK_FEATURE_DIM, dtype=np.float32), 0.0

    # 1. Wrist-relative translation
    wrist = lm[0:1, :]
    rel = lm - wrist

    # 2. Palm-scale normalization (wrist 0 to middle MCP 9; fallback to max norm)
    palm_scale = float(np.linalg.norm(rel[9]))
    if palm_scale < 1e-5:
        palm_scale = float(np.max(np.linalg.norm(rel, axis=1)))
    if palm_scale < 1e-5:
        return np.zeros(LANDMARK_FEATURE_DIM, dtype=np.float32), 0.0

    norm_coords = rel / palm_scale  # (21, 3)

    # 3. Bone direction unit vectors (20, 3)
    bone_vecs = []
    for a, b in HAND_BONES:
        v = norm_coords[b] - norm_coords[a]
        n = float(np.linalg.norm(v))
        bone_vecs.append(v / n if n > 1e-6 else np.zeros(3, dtype=np.float32))
    bone_vecs_arr = np.asarray(bone_vecs, dtype=np.float32).reshape(-1)  # (60,)

    # 4. Joint cosines (15,)
    joint_cos = []
    for a, b, c in JOINT_TRIPLETS:
        v1 = norm_coords[a] - norm_coords[b]
        v2 = norm_coords[c] - norm_coords[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        else:
            cos_val = 0.0
        joint_cos.append(cos_val)
    joint_cos_arr = np.asarray(joint_cos, dtype=np.float32)

    # 5. Fingertip-to-wrist distances (5,)
    tip_wrist = np.linalg.norm(norm_coords[FINGERTIPS], axis=1).astype(np.float32)

    # 6. Pairwise inter-fingertip distances (10,)
    inter_tip = []
    for i in range(len(FINGERTIPS)):
        for j in range(i + 1, len(FINGERTIPS)):
            d = float(np.linalg.norm(norm_coords[FINGERTIPS[i]] - norm_coords[FINGERTIPS[j]]))
            inter_tip.append(d)
    inter_tip_arr = np.asarray(inter_tip, dtype=np.float32)

    # 7. Handedness scalar (1,)
    h_lower = (handedness or "").strip().lower()
    if h_lower == "right":
        h_val = 1.0
    elif h_lower == "left":
        h_val = -1.0
    else:
        h_val = 0.0

    feats = np.concatenate([
        norm_coords.reshape(-1),
        bone_vecs_arr,
        joint_cos_arr,
        tip_wrist,
        inter_tip_arr,
        np.array([h_val], dtype=np.float32),
    ]).astype(np.float32)

    return feats, 1.0

