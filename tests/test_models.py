import numpy as np
from core.landmark_features import LANDMARK_FEATURE_DIM
from models.adaptive_fusion import QUALITY_FEATURE_DIM, build_fusion_model, compute_quality_indicators
from models.landmark_encoder import build_geometry_classifier
from models.motion_encoder import build_motion_encoder


def test_geometry_and_motion_model_shapes():
    g_model = build_geometry_classifier(num_classes=24)
    out_g = g_model(np.zeros((2, LANDMARK_FEATURE_DIM), dtype=np.float32), training=False).numpy()
    assert out_g.shape == (2, 24)
    assert np.allclose(out_g.sum(axis=1), 1.0, atol=1e-5)

    m_model = build_motion_encoder(seq_len=32, feature_dim=173, num_classes=5)
    out_m = m_model(np.zeros((2, 32, 173), dtype=np.float32), training=False).numpy()
    assert out_m.shape == (2, 5)
    assert np.allclose(out_m.sum(axis=1), 1.0, atol=1e-5)


def test_fusion_gate_outputs_bounded_in_0_1():
    model, _ = build_fusion_model(
        num_classes=24,
        backbone_name="custom_cnn",
        visual_input_shape=(128, 128, 3),
        fusion_mode="reliability_gate",
        weights=None,
    )
    xv = np.random.rand(2, 128, 128, 3).astype(np.float32)
    xl = np.random.randn(2, LANDMARK_FEATURE_DIM).astype(np.float32)
    xq = np.random.rand(2, QUALITY_FEATURE_DIM).astype(np.float32)
    out = model([xv, xl, xq], training=False)
    probs = out["class_probs"].numpy()
    gates = out["gate_weights"].numpy()
    assert probs.shape == (2, 24)
    assert gates.shape == (2, 128)
    assert np.all((gates >= 0.0) & (gates <= 1.0))

    q = compute_quality_indicators(np.zeros((64, 64, 3), dtype=np.uint8), 0.9, 1.0, 0.8, 0.1)
    assert q.shape == (QUALITY_FEATURE_DIM,)
    assert np.all((q >= 0.0) & (q <= 1.0))

