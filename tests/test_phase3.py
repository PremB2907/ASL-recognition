import base64
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from core.inference_backend import TFLiteXNNPACKCPUBackend
from dataset.collection_dashboard import STATIC_24_CLASSES, app as dash_app, compute_global_quality_report
from dataset.validate_new_dataset import validate_new_dataset


def test_dashboard_preview_and_static_rejection_logging(tmp_path, monkeypatch):
    client = dash_app.test_client()
    blank = np.full((120, 160, 3), 180, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", blank)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    r_prev = client.post("/api/preview_frame", json={"frame": b64})
    assert r_prev.status_code == 200
    assert r_prev.get_json()["hand_detected"] is False

    # J and Z must be rejected in 24-class static mode
    r_jz = client.post("/api/collect/static", json={
        "participant_id": "P_TEST",
        "gesture_label": "J",
        "consent_verified": True,
        "frame": b64,
    })
    assert r_jz.status_code == 400

    # Quality report endpoint works
    r_q = client.get("/api/quality_report?profile=pilot")
    assert r_q.status_code == 200
    assert "total_accepted" in r_q.get_json()


def test_validate_new_dataset_fails_clearly_when_empty(tmp_path):
    rep = validate_new_dataset(tmp_path, profile="pilot")
    assert rep["all_ready"] is False
    assert rep["readiness"]["participant_independent_splitting"] is False
    assert rep["readiness"]["dynamic_model_training"] is False
    assert len(rep["counts"]["missing_static_classes"]) == 24


def test_tflite_backend_parity_on_small_cnn():
    inp = tf.keras.Input(shape=(32, 32, 3))
    x = tf.keras.layers.Conv2D(4, 3, activation="relu")(inp)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    out = tf.keras.layers.Dense(4, activation="softmax")(x)
    model = tf.keras.Model(inp, out)

    x_test = np.random.rand(3, 32, 32, 3).astype(np.float32)
    probs_tf = model(x_test, training=False).numpy()

    tflite_be = TFLiteXNNPACKCPUBackend.from_keras_model(model)
    probs_lite = tflite_be.predict_probs(x_test)

    assert probs_lite.shape == (3, 4)
    assert np.allclose(probs_tf, probs_lite, atol=1e-5)

