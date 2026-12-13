"""
Shared ASL-Fusion Recognition Pipeline.
Used identically by the Flask web server, desktop/CLI evaluation, and latency benchmarks.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import tensorflow as tf

from core.adaptive_roi import ROIResult, extract_roi
from core.hand_detector import HandDetection, MediaPipeTaskHandDetector
from core.landmark_features import extract_landmark_features
from core.motion_buffer import MotionSequenceBuffer
from core.temporal_decoder import AdaptiveTemporalDecoder, DecoderConfig, DecoderOutput
from core.uncertainty import apply_temperature_scaling, compute_prediction_uncertainty
from models.adaptive_fusion import compute_quality_indicators


@dataclass
class PipelineConfig:
    model_path: str = "sign_model.h5"
    labels_path: str = "labels.json"
    hand_landmarker_path: str = "hand_landmarker.task"
    roi_strategy: str = "fixed_legacy"  # "fixed_legacy" or "adaptive"
    img_size: int = 300
    preprocessing_mode: str = "legacy_01"  # "legacy_01", "mobilenet_v2", "mobilenet_v3", "efficientnet_v2"
    recognition_mode: str = "static_24"    # "static_24" or "legacy_26" or "dynamic_26"
    temperature: float = 1.0
    motion_model_path: Optional[str] = None
    decoder_config: DecoderConfig = field(default_factory=DecoderConfig)


class SharedModelRunner:
    """Thread-safe model & detector holder shared across sessions."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.detector = MediaPipeTaskHandDetector(
            model_path=cfg.hand_landmarker_path,
            max_hands=1,
            min_detection_confidence=0.5,
            min_presence_confidence=0.5,
        )
        with open(cfg.labels_path, "r", encoding="utf-8") as f:
            raw_labels = json.load(f)
        self.idx_to_label = {int(k): str(v) for k, v in raw_labels.items()}

        model_file = Path(cfg.model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model not found: {model_file}")
        # Prevent accidental loading of smoke-test checkpoints in production/publication
        if "smoke" in model_file.parts or model_file.name.startswith("smoke_"):
            raise ValueError(f"Refusing to load smoke-test checkpoint as production/publication model: {model_file}")
        meta_file = model_file.with_suffix(".meta.json")
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as mf:
                if json.load(mf).get("smoke_test", False):
                    raise ValueError(f"Refusing to load smoke-test checkpoint (flagged in {meta_file}): {model_file}")
        self.model = tf.keras.models.load_model(str(model_file), compile=False)
        self.is_fusion_model = isinstance(self.model.inputs, list) and len(self.model.inputs) == 3

        @tf.function(experimental_relax_shapes=True)
        def _infer_fn(inputs):
            return self.model(inputs, training=False)

        self._infer_fn = _infer_fn

        # Warm up
        dummy_img = tf.zeros((1, cfg.img_size, cfg.img_size, 3), dtype=tf.float32)
        if self.is_fusion_model:
            dummy_lm = tf.zeros((1, 154), dtype=tf.float32)
            dummy_q = tf.zeros((1, 7), dtype=tf.float32)
            _ = self._infer_fn([dummy_img, dummy_lm, dummy_q])
        else:
            _ = self._infer_fn(dummy_img)

        self.motion_model = None
        if cfg.motion_model_path and Path(cfg.motion_model_path).exists():
            self.motion_model = tf.keras.models.load_model(cfg.motion_model_path, compile=False)

    def _preprocess_visual(self, roi_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.cfg.img_size or rgb.shape[1] != self.cfg.img_size:
            rgb = cv2.resize(rgb, (self.cfg.img_size, self.cfg.img_size))
        arr = rgb.astype(np.float32)
        mode = self.cfg.preprocessing_mode
        if mode in ("legacy_01", "custom_cnn"):
            arr = arr / 255.0
        elif mode == "mobilenet_v2":
            arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
        elif mode == "mobilenet_v3":
            arr = tf.keras.applications.mobilenet_v3.preprocess_input(arr)
        elif mode == "efficientnet_v2":
            arr = tf.keras.applications.efficientnet_v2.preprocess_input(arr)
        else:
            arr = arr / 255.0
        return arr[np.newaxis, ...]

    def predict_frame_features(
        self,
        roi_bgr: np.ndarray,
        lm_feats: np.ndarray,
        quality_vec: np.ndarray,
    ) -> Dict[str, Any]:
        vis_in = self._preprocess_visual(roi_bgr)
        if self.is_fusion_model:
            out = self._infer_fn([vis_in, lm_feats[np.newaxis, ...], quality_vec[np.newaxis, ...]])
            probs = out["class_probs"].numpy()[0]
            gate = out["gate_weights"].numpy()[0]
            gate_mean = float(np.mean(gate))
        else:
            probs = self._infer_fn(vis_in).numpy()[0]
            gate_mean = 1.0

        if abs(self.cfg.temperature - 1.0) > 1e-4:
            probs = apply_temperature_scaling(probs, self.cfg.temperature, is_logits=False)

        # In static_24 mode, mask out J and Z if model has 26 outputs
        if self.cfg.recognition_mode == "static_24" and len(probs) == 26:
            probs = probs.copy()
            for idx, lbl in self.idx_to_label.items():
                if lbl in ("J", "Z"):
                    probs[idx] = 0.0
            s = float(np.sum(probs))
            if s > 0:
                probs = probs / s

        unc = compute_prediction_uncertainty(probs)
        top_idx = int(np.argmax(probs))
        letter = self.idx_to_label.get(top_idx, f"Class_{top_idx}")
        return {
            "letter": letter,
            "probs": probs,
            "confidence": unc["confidence"],
            "margin": unc["margin"],
            "normalized_entropy": unc["normalized_entropy"],
            "gate_visual_weight": gate_mean,
            "gate_geometry_weight": 1.0 - gate_mean,
        }


class ClientRecognitionSession:
    """Isolated per-client state (temporal decoder + motion buffer)."""

    def __init__(self, runner: SharedModelRunner):
        self.runner = runner
        self.decoder = AdaptiveTemporalDecoder(config=runner.cfg.decoder_config)
        self.motion_buffer = MotionSequenceBuffer(max_len=32, max_gap_sec=0.5)

    def process_bgr_frame(self, bgr_frame: np.ndarray, mirror: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if bgr_frame is None or bgr_frame.size == 0:
            return {"success": False, "error": "empty_frame"}

        frame = cv2.flip(bgr_frame, 1) if mirror else bgr_frame
        now_mono = time.monotonic()

        t_det0 = time.perf_counter()
        dets = self.runner.detector.detect(frame)
        t_det1 = time.perf_counter()

        if not dets:
            self.motion_buffer.push(now_mono, None)
            dec_out = self.decoder.update(
                hand_detected=False, letter=None, confidence=0.0, margin=0.0, timestamp=now_mono
            )
            t_end = time.perf_counter()
            return {
                "success": True,
                "hand_detected": False,
                "letter": None,
                "confidence": 0.0,
                "margin": 0.0,
                "normalized_entropy": 1.0,
                "word": dec_out.word,
                "decoder_state": dec_out.state.value,
                "progress": 0.0,
                "gate_visual_weight": None,
                "gate_geometry_weight": None,
                "motion_energy": 0.0,
                "motion_mode": "disabled" if self.runner.motion_model is None else "active",
                "timings_ms": {
                    "hand_detect_ms": round((t_det1 - t_det0) * 1000.0, 3),
                    "total_ms": round((t_end - t0) * 1000.0, 3),
                },
            }

        det: HandDetection = dets[0]
        self.motion_buffer.push(now_mono, det.landmarks_norm, handedness=det.handedness)
        motion_energy = self.motion_buffer.compute_motion_energy(window=5)

        t_roi0 = time.perf_counter()
        roi_res: ROIResult = extract_roi(
            frame,
            det.bbox,
            img_size=self.runner.cfg.img_size,
            strategy=self.runner.cfg.roi_strategy,
            landmarks_px=det.landmarks_px,
        )
        t_roi1 = time.perf_counter()

        if not roi_res.valid or roi_res.crop is None:
            dec_out = self.decoder.update(
                hand_detected=True, letter=None, confidence=0.0, margin=0.0, timestamp=now_mono
            )
            return {
                "success": True,
                "hand_detected": True,
                "roi_valid": False,
                "roi_reason": roi_res.reason,
                "letter": None,
                "confidence": 0.0,
                "margin": 0.0,
                "word": dec_out.word,
                "decoder_state": dec_out.state.value,
            }

        t_lm0 = time.perf_counter()
        lm_feats, lm_avail = extract_landmark_features(det.landmarks_norm, handedness=det.handedness)
        lm_stability = max(0.0, min(1.0, 1.0 - (motion_energy / 2.0)))
        q_vec = compute_quality_indicators(
            roi_res.crop,
            hand_visibility=roi_res.hand_visibility_ratio,
            landmark_available=lm_avail,
            landmark_stability=lm_stability,
            out_of_frame_ratio=roi_res.out_of_frame_ratio,
        )
        t_lm1 = time.perf_counter()

        t_inf0 = time.perf_counter()
        pred = self.runner.predict_frame_features(roi_res.crop, lm_feats, q_vec)
        t_inf1 = time.perf_counter()

        t_dec0 = time.perf_counter()
        dec_out: DecoderOutput = self.decoder.update(
            hand_detected=True,
            letter=pred["letter"],
            confidence=pred["confidence"],
            margin=pred["margin"],
            normalized_entropy=pred["normalized_entropy"],
            motion_energy=motion_energy,
            timestamp=now_mono,
        )
        t_dec1 = time.perf_counter()

        return {
            "success": True,
            "hand_detected": True,
            "roi_valid": True,
            "bbox": list(det.bbox),
            "handedness": det.handedness,
            "letter": pred["letter"] if pred["confidence"] >= self.decoder.cfg.confidence_threshold else None,
            "raw_top1_letter": pred["letter"],
            "confidence": round(pred["confidence"], 4),
            "margin": round(pred["margin"], 4),
            "normalized_entropy": round(pred["normalized_entropy"], 4),
            "gate_visual_weight": round(pred["gate_visual_weight"], 4),
            "gate_geometry_weight": round(pred["gate_geometry_weight"], 4),
            "motion_energy": round(motion_energy, 4),
            "motion_mode": "disabled" if self.runner.motion_model is None else "active",
            "decoder_state": dec_out.state.value,
            "accepted_letter": dec_out.accepted_letter,
            "progress": dec_out.progress,
            "word": dec_out.word,
            "timings_ms": {
                "hand_detect_ms": round((t_det1 - t_det0) * 1000.0, 3),
                "roi_ms": round((t_roi1 - t_roi0) * 1000.0, 3),
                "landmark_feat_ms": round((t_lm1 - t_lm0) * 1000.0, 3),
                "model_infer_ms": round((t_inf1 - t_inf0) * 1000.0, 3),
                "decoder_ms": round((t_dec1 - t_dec0) * 1000.0, 3),
                "total_ms": round((t_dec1 - t0) * 1000.0, 3),
            },
        }
