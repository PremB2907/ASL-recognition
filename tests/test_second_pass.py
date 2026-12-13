import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.landmark_features import LANDMARK_FEATURE_DIM
from core.recognition_pipeline import PipelineConfig, SharedModelRunner
from core.temporal_decoder import AdaptiveTemporalDecoder, DecoderConfig, DecoderState
from core.uncertainty import (
    apply_temperature_scaling,
    brier_score_multiclass,
    expected_calibration_error,
    fit_temperature,
)
from dataset.collection_dashboard import app as dash_app, compute_participant_progress
from models.adaptive_fusion import QUALITY_FEATURE_DIM, build_fusion_model


@pytest.mark.parametrize("mode", ["concat", "fixed", "learned_gate", "reliability_gate"])
def test_all_fusion_modes_and_gate_sensitivity(mode):
    model, _ = build_fusion_model(
        num_classes=24,
        backbone_name="custom_cnn",
        visual_input_shape=(96, 96, 3),
        fusion_mode=mode,
        modality_dropout=0.2,
        weights=None,
    )
    xv = np.random.rand(2, 96, 96, 3).astype(np.float32)
    xl = np.random.randn(2, LANDMARK_FEATURE_DIM).astype(np.float32)
    xq = np.random.rand(2, QUALITY_FEATURE_DIM).astype(np.float32)
    out = model([xv, xl, xq], training=False)
    assert out["class_probs"].shape == (2, 24)
    assert out["gate_weights"].shape == (2, 128)
    assert np.allclose(out["class_probs"].numpy().sum(axis=1), 1.0, atol=1e-5)

    if mode == "reliability_gate":
        xq_bad = np.zeros((2, QUALITY_FEATURE_DIM), dtype=np.float32)
        out_bad = model([xv, xl, xq_bad], training=False)
        # Gate weights must respond when quality vector q changes
        assert not np.allclose(out["gate_weights"].numpy(), out_bad["gate_weights"].numpy())


def test_temporal_decoder_adaptive_duration_and_entropy_reset():
    cfg = DecoderConfig(
        confidence_threshold=0.70,
        margin_threshold=0.10,
        max_normalized_entropy=0.50,
        base_confirm_sec=1.0,
        min_confirm_sec=0.5,
        max_confirm_sec=1.8,
        adaptive_confirmation=True,
        release_cooldown_sec=0.3,
        min_consistent_frames=2,
    )
    dec = AdaptiveTemporalDecoder(cfg)
    out_calm = dec.update(True, "C", 0.95, 0.80, 0.05, motion_energy=0.0, timestamp=1.0)
    out_mov = dec.update(True, "C", 0.95, 0.80, 0.05, motion_energy=2.0, timestamp=1.1)
    assert out_mov.effective_confirm_sec > out_calm.effective_confirm_sec

    # High entropy rejects and resets to TRANSITION
    out_ent = dec.update(True, "C", 0.80, 0.20, normalized_entropy=0.85, motion_energy=0.0, timestamp=1.2)
    assert out_ent.state == DecoderState.TRANSITION
    assert out_ent.rejected_reason == "uncertain_prediction"

    # Word manipulation helpers
    dec.word = "AB"
    assert dec.add_space() == "AB "
    assert dec.add_space() == "AB "  # no double space
    assert dec.backspace() == "AB"


def test_calibration_ece_brier_and_temperature_scaling():
    rng = np.random.default_rng(123)
    logits = rng.normal(0.0, 2.5, size=(100, 5))
    y_true = np.argmax(logits, axis=1)
    # Introduce 20% realistic misclassifications so high-confidence logits are overconfident
    flip_idx = rng.choice(len(y_true), size=20, replace=False)
    y_true[flip_idx] = (y_true[flip_idx] + 1) % 5
    over_probs = apply_temperature_scaling(logits * 3.0, 1.0, is_logits=True)
    nll_before = float(-np.mean(np.log(np.clip(over_probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    t_opt = fit_temperature(over_probs, y_true, is_logits=False)
    cal_probs = apply_temperature_scaling(over_probs, t_opt, is_logits=False)
    nll_after = float(-np.mean(np.log(np.clip(cal_probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    ece_after, _ = expected_calibration_error(cal_probs, y_true)
    brier = brier_score_multiclass(cal_probs, y_true)
    assert t_opt > 1.0
    assert nll_after < nll_before
    assert 0.0 <= ece_after <= 1.0
    assert 0.0 <= brier <= 2.0


def test_smoke_checkpoint_loading_guard(tmp_path):
    fake_ckpt = tmp_path / "smoke_test_model.keras"
    fake_ckpt.write_bytes(b"dummy")
    cfg = PipelineConfig(model_path=str(fake_ckpt))
    with pytest.raises(ValueError, match="smoke-test"):
        SharedModelRunner(cfg)

    named_ckpt = tmp_path / "candidate.keras"
    named_ckpt.write_bytes(b"dummy")
    (tmp_path / "candidate.meta.json").write_text(json.dumps({"smoke_test": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="smoke-test"):
        SharedModelRunner(PipelineConfig(model_path=str(named_ckpt)))


def test_collection_dashboard_consent_and_progress(tmp_path):
    # Progress calculation on empty dir
    prog = compute_participant_progress("P999", data_root=tmp_path)
    assert prog["static_completed_classes"] == 0
    assert len(prog["missing_static_classes"]) == 24
    assert prog["j_remaining"] == 10
    assert prog["z_remaining"] == 10

    client = dash_app.test_client()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # Missing consent must be rejected with 400
    r = client.post("/api/collect/static", json={
        "participant_id": "P999",
        "gesture_label": "A",
        "consent_verified": False,
        "frame": b64,
    })
    assert r.status_code == 400
