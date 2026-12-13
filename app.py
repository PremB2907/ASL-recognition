"""
ASL-Fusion Web Application Server.
Upgraded with:
- Shared recognition pipeline (MediaPipe Tasks + TensorFlow + AdaptiveTemporalDecoder)
- Per-client session isolation (no shared global word/state across users)
- Production-safe defaults (request size limits, debug=False)
- Static 24-class default mode & live research telemetry
"""

from __future__ import annotations

import base64
import os
import threading
import time
import uuid
from collections import OrderedDict
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory

from core.recognition_pipeline import ClientRecognitionSession, PipelineConfig, SharedModelRunner
from core.temporal_decoder import DecoderConfig

MODEL_PATH = os.environ.get("ASL_MODEL_PATH", "sign_model.h5")
LABELS_PATH = os.environ.get("ASL_LABELS_PATH", "labels.json")
LANDMARKER_PATH = os.environ.get("ASL_LANDMARKER_PATH", "hand_landmarker.task")
MAX_SESSIONS = 128

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # 4 MB max frame payload

_init_lock = threading.Lock()
_sessions_lock = threading.Lock()
_runner: Optional[SharedModelRunner] = None
_sessions: OrderedDict[str, ClientRecognitionSession] = OrderedDict()


def get_runner() -> Optional[SharedModelRunner]:
    global _runner
    if _runner is not None:
        return _runner
    with _init_lock:
        if _runner is None and os.path.exists(MODEL_PATH):
            cfg = PipelineConfig(
                model_path=MODEL_PATH,
                labels_path=LABELS_PATH,
                hand_landmarker_path=LANDMARKER_PATH,
                roi_strategy="fixed_legacy",
                img_size=300,
                preprocessing_mode="legacy_01",
                recognition_mode="static_24",
                decoder_config=DecoderConfig(
                    confidence_threshold=0.70,
                    margin_threshold=0.10,
                    base_confirm_sec=1.5,
                ),
            )
            _runner = SharedModelRunner(cfg)
    return _runner


def get_session(session_id: str) -> Optional[ClientRecognitionSession]:
    runner = get_runner()
    if runner is None:
        return None
    with _sessions_lock:
        if session_id in _sessions:
            _sessions.move_to_end(session_id)
            return _sessions[session_id]
        sess = ClientRecognitionSession(runner)
        _sessions[session_id] = sess
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return sess


def _extract_session_id(data: Optional[dict] = None) -> str:
    if data and isinstance(data.get("session_id"), str) and data["session_id"].strip():
        return data["session_id"].strip()[:64]
    hdr = request.headers.get("X-Session-Id", "").strip()
    if hdr:
        return hdr[:64]
    arg = request.args.get("session_id", "").strip()
    if arg:
        return arg[:64]
    return "default_client"


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    if not isinstance(data_url, str) or not data_url:
        return None
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    try:
        img_bytes = base64.b64decode(encoded, validate=True)
    except Exception:
        return None
    nparr = np.frombuffer(img_bytes, np.uint8)
    if nparr.size == 0:
        return None
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/status", methods=["GET"])
def status():
    runner = get_runner()
    sid = _extract_session_id()
    word = ""
    if runner is not None:
        with _sessions_lock:
            if sid in _sessions:
                word = _sessions[sid].decoder.word
    gpus = tf.config.list_physical_devices("GPU")
    return jsonify({
        "status": "online",
        "model_loaded": runner is not None,
        "model_path": MODEL_PATH,
        "recognition_mode": runner.cfg.recognition_mode if runner else "static_24",
        "motion_enabled": bool(runner and runner.motion_model is not None),
        "gpu_active": len(gpus) > 0,
        "classes_count": len(runner.idx_to_label) if runner else 0,
        "word": word,
    })


@app.route("/process_frame", methods=["POST"])
def process_frame():
    data = request.get_json(silent=True)
    if not data or "frame" not in data:
        return jsonify({"success": False, "error": "No frame received"}), 400

    sid = _extract_session_id(data)
    sess = get_session(sid)
    if sess is None:
        return jsonify({
            "success": False,
            "error": "Model file not found or failed to load.",
        }), 400

    img = decode_base64_image(data["frame"])
    if img is None or img.size == 0:
        return jsonify({"success": False, "error": "Invalid frame data"}), 400

    # Optional mode switch (static_24 vs legacy_26; dynamic_26 disabled if untrained)
    req_mode = data.get("recognition_mode")
    if req_mode in ("static_24", "legacy_26"):
        sess.runner.cfg.recognition_mode = req_mode

    try:
        res = sess.process_bgr_frame(img, mirror=True)
        res["session_id"] = sid
        return jsonify(res)
    except Exception as err:
        return jsonify({"success": False, "error": str(err)}), 500


@app.route("/get_text", methods=["GET"])
def get_text():
    sid = _extract_session_id()
    sess = get_session(sid)
    return jsonify({"text": sess.decoder.word if sess else ""})


@app.route("/clear_text", methods=["GET", "POST"])
def clear_text():
    data = request.get_json(silent=True)
    sid = _extract_session_id(data)
    sess = get_session(sid)
    if sess:
        sess.decoder.clear_word()
        return jsonify({"success": True, "word": sess.decoder.word})
    return jsonify({"success": True, "word": ""})


@app.route("/backspace", methods=["POST"])
def backspace():
    data = request.get_json(silent=True)
    sid = _extract_session_id(data)
    sess = get_session(sid)
    if sess:
        return jsonify({"success": True, "word": sess.decoder.backspace()})
    return jsonify({"success": True, "word": ""})


@app.route("/add_space", methods=["POST"])
def add_space():
    data = request.get_json(silent=True)
    sid = _extract_session_id(data)
    sess = get_session(sid)
    if sess:
        return jsonify({"success": True, "word": sess.decoder.add_space()})
    return jsonify({"success": True, "word": ""})


if __name__ == "__main__":
    get_runner()
    app.run(host="127.0.0.1", port=5000, debug=False)
