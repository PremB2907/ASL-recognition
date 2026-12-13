"""
Timestamp-aware sliding window buffer for dynamic ASL gesture (J/Z)
and motion stability estimation.

Preserves global hand trajectory (wrist & fingertips) as well as
hand-relative geometry so J and Z movements are never normalized away.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

from core.landmark_features import extract_landmark_features


@dataclass
class MotionFrame:
    timestamp_sec: float
    landmarks_norm: np.ndarray  # (21, 3) in image-normalized [0, 1] space
    handedness: str = "Unknown"


class MotionSequenceBuffer:
    """
    Maintains a monotonic-timestamp sequence of hand landmarks for
    motion stability estimation and dynamic J/Z sequence encoding.
    """

    def __init__(self, max_len: int = 32, max_gap_sec: float = 0.5):
        self.max_len = max_len
        self.max_gap_sec = max_gap_sec
        self._frames: Deque[MotionFrame] = deque(maxlen=max_len)
        self._last_ts: Optional[float] = None

    def clear(self) -> None:
        self._frames.clear()
        self._last_ts = None

    def push(
        self,
        timestamp_sec: float,
        landmarks_norm: Optional[np.ndarray],
        handedness: str = "Unknown",
    ) -> bool:
        """
        Add a frame if timestamp is monotonic and landmarks are valid.
        Returns True if accepted, False if rejected (stale/out-of-order or missing landmarks).
        """
        if self._last_ts is not None and timestamp_sec < self._last_ts:
            # Out-of-order / stale frame
            return False

        if self._last_ts is not None and (timestamp_sec - self._last_ts) > self.max_gap_sec:
            # Long gap -> reset continuity
            self._frames.clear()

        if landmarks_norm is None:
            self._last_ts = timestamp_sec
            return False

        lm = np.asarray(landmarks_norm, dtype=np.float32)
        if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
            self._last_ts = timestamp_sec
            return False

        self._frames.append(MotionFrame(timestamp_sec=float(timestamp_sec), landmarks_norm=lm, handedness=handedness))
        self._last_ts = float(timestamp_sec)
        return True

    def __len__(self) -> int:
        return len(self._frames)

    def compute_motion_energy(self, window: int = 5) -> float:
        """
        Compute recent wrist + index + pinky speed in normalized image units/sec.
        Low values indicate a steady static hold; high values indicate motion.
        """
        if len(self._frames) < 2:
            return 0.0
        frames = list(self._frames)[-window:]
        speeds = []
        key_pts = [0, 8, 20]  # wrist, index tip, pinky tip
        for i in range(1, len(frames)):
            dt = max(1e-3, frames[i].timestamp_sec - frames[i - 1].timestamp_sec)
            disp = np.linalg.norm(
                frames[i].landmarks_norm[key_pts, :2] - frames[i - 1].landmarks_norm[key_pts, :2],
                axis=1,
            )
            speeds.append(float(np.mean(disp) / dt))
        return float(np.mean(speeds)) if speeds else 0.0

    def to_sequence_tensor(self, seq_len: int = 32) -> Tuple[np.ndarray, float]:
        """
        Convert buffered frames into a fixed-length (seq_len, D) tensor combining:
        - Global wrist trajectory relative to sequence start (3)
        - Index tip (8) and pinky tip (20) global trajectory relative to start (6)
        - Per-frame velocity of wrist, index tip, pinky tip (9)
        - dt since previous frame (1)
        - Hand-relative geometric features (154)
        Total D = 173 per timestep.
        """
        feat_dim = 3 + 6 + 9 + 1 + 154
        out = np.zeros((seq_len, feat_dim), dtype=np.float32)
        if len(self._frames) == 0:
            return out, 0.0

        frames = list(self._frames)[-seq_len:]
        origin_wrist = frames[0].landmarks_norm[0].copy()
        origin_idx = frames[0].landmarks_norm[8].copy()
        origin_pnk = frames[0].landmarks_norm[20].copy()

        seq_feats = []
        for i, fr in enumerate(frames):
            lm = fr.landmarks_norm
            g_wrist = lm[0] - origin_wrist
            g_idx = lm[8] - origin_idx
            g_pnk = lm[20] - origin_pnk

            if i == 0:
                dt = 0.0
                vel = np.zeros(9, dtype=np.float32)
            else:
                dt = max(1e-3, fr.timestamp_sec - frames[i - 1].timestamp_sec)
                prev_lm = frames[i - 1].landmarks_norm
                v_w = (lm[0] - prev_lm[0]) / dt
                v_i = (lm[8] - prev_lm[8]) / dt
                v_p = (lm[20] - prev_lm[20]) / dt
                vel = np.concatenate([v_w, v_i, v_p]).astype(np.float32)

            geom, _ = extract_landmark_features(lm, handedness=fr.handedness)
            row = np.concatenate([
                g_wrist,
                g_idx,
                g_pnk,
                vel,
                np.array([dt], dtype=np.float32),
                geom,
            ]).astype(np.float32)
            seq_feats.append(row)

        seq_arr = np.stack(seq_feats, axis=0)
        # Right-align into (seq_len, feat_dim)
        out[-len(seq_arr):] = seq_arr
        return out, 1.0

