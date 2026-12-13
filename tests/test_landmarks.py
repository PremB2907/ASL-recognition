import numpy as np
from core.landmark_features import LANDMARK_FEATURE_DIM, extract_landmark_features


def test_missing_landmarks_returns_zeros_and_flag_zero():
    feats, avail = extract_landmark_features(None)
    assert feats.shape == (LANDMARK_FEATURE_DIM,)
    assert avail == 0.0
    assert np.all(feats == 0.0)

    nan_lm = np.full((21, 3), np.nan, dtype=np.float32)
    feats2, avail2 = extract_landmark_features(nan_lm)
    assert avail2 == 0.0
    assert np.all(feats2 == 0.0)


def test_translation_scale_invariance_and_orientation_preservation():
    rng = np.random.default_rng(7)
    base = rng.normal(0.5, 0.1, size=(21, 3)).astype(np.float32)
    base[0] = [0.5, 0.5, 0.0]
    base[9] = [0.5, 0.3, 0.0]

    f1, a1 = extract_landmark_features(base, handedness="Right")
    assert a1 == 1.0
    assert f1.shape == (LANDMARK_FEATURE_DIM,)

    # Translate + scale -> should produce identical features
    scaled = base * 2.5 + np.array([1.2, -0.4, 0.3], dtype=np.float32)
    f2, a2 = extract_landmark_features(scaled, handedness="Right")
    assert a2 == 1.0
    assert np.allclose(f1, f2, atol=1e-5)

    # Rotate 180 deg in xy -> orientation-sensitive features MUST change
    rotated = base.copy()
    rotated[:, 0] = -rotated[:, 0]
    rotated[:, 1] = -rotated[:, 1]
    f3, _ = extract_landmark_features(rotated, handedness="Right")
    assert not np.allclose(f1, f3, atol=1e-2)

