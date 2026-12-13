"""
Unified Adaptive Temporal Decoder for ASL-Fusion.

Replaces duplicated desktop and web temporal logic with a single
state-machine implementation supporting:
- IDLE, CANDIDATE, CONFIRMING, COMMITTED, RELEASE, TRANSITION states
- Monotonic timestamps & out-of-order frame protection
- Low-confidence / margin / high-entropy reset
- Missing-hand timeout reset
- Release / cooldown gating to prevent repeated appends during a single hold
- Adaptive confirmation duration based on confidence, margin, and motion stability
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


class DecoderState(str, Enum):
    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    CONFIRMING = "CONFIRMING"
    COMMITTED = "COMMITTED"
    RELEASE = "RELEASE"
    TRANSITION = "TRANSITION"


@dataclass
class DecoderConfig:
    confidence_threshold: float = 0.70
    margin_threshold: float = 0.10
    max_normalized_entropy: float = 0.65
    base_confirm_sec: float = 1.2
    min_confirm_sec: float = 0.6
    max_confirm_sec: float = 2.0
    adaptive_confirmation: bool = True
    max_frame_gap_sec: float = 0.4
    release_cooldown_sec: float = 0.6
    max_motion_energy_for_static: float = 1.5
    min_consistent_frames: int = 3


@dataclass
class DecoderOutput:
    state: DecoderState
    accepted_letter: Optional[str]
    candidate_letter: Optional[str]
    progress: float
    effective_confirm_sec: float
    word: str
    rejected_reason: Optional[str]


class AdaptiveTemporalDecoder:
    """Shared stateful temporal decoder (one instance per client/session)."""

    def __init__(
        self,
        config: Optional[DecoderConfig] = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ):
        self.cfg = config or DecoderConfig()
        self._clock = clock_fn
        self.reset_all()

    def reset_all(self) -> None:
        self.word: str = ""
        self.reset_gesture_state()
        self._last_timestamp: Optional[float] = None
        self._last_commit_time: float = -1e9
        self._last_committed_letter: Optional[str] = None

    def reset_gesture_state(self) -> None:
        self.state: DecoderState = DecoderState.IDLE
        self._candidate: Optional[str] = None
        self._candidate_start: float = 0.0
        self._consistent_count: int = 0
        self._last_seen_time: Optional[float] = None

    def clear_word(self) -> None:
        self.word = ""
        self.reset_gesture_state()

    def backspace(self) -> str:
        if self.word:
            self.word = self.word[:-1]
        return self.word

    def add_space(self) -> str:
        if self.word and not self.word.endswith(" "):
            self.word += " "
        return self.word

    def _compute_effective_confirm_sec(
        self,
        confidence: float,
        margin: float,
        motion_energy: float,
    ) -> float:
        if not self.cfg.adaptive_confirmation:
            return self.cfg.base_confirm_sec
        # Higher confidence & margin -> faster confirmation; higher motion -> slower
        quality = 0.6 * min(1.0, max(0.0, confidence)) + 0.4 * min(1.0, max(0.0, margin * 2.0))
        motion_penalty = min(0.5, max(0.0, motion_energy / max(1e-3, self.cfg.max_motion_energy_for_static)) * 0.4)
        factor = (1.25 - 0.55 * quality) + motion_penalty
        eff = self.cfg.base_confirm_sec * factor
        return float(max(self.cfg.min_confirm_sec, min(self.cfg.max_confirm_sec, eff)))

    def update(
        self,
        hand_detected: bool,
        letter: Optional[str],
        confidence: float,
        margin: float,
        normalized_entropy: float = 0.0,
        motion_energy: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> DecoderOutput:
        now = float(self._clock() if timestamp is None else timestamp)

        # Reject out-of-order / stale timestamps
        if self._last_timestamp is not None and now < self._last_timestamp:
            return DecoderOutput(
                state=self.state,
                accepted_letter=None,
                candidate_letter=self._candidate,
                progress=0.0,
                effective_confirm_sec=self.cfg.base_confirm_sec,
                word=self.word,
                rejected_reason="stale_timestamp",
            )
        self._last_timestamp = now

        # Missing hand handling
        if not hand_detected or letter is None:
            if self._last_seen_time is not None and (now - self._last_seen_time) > self.cfg.max_frame_gap_sec:
                self.reset_gesture_state()
                self._last_committed_letter = None
            elif self.state in (DecoderState.COMMITTED, DecoderState.RELEASE):
                self.state = DecoderState.RELEASE
            else:
                self.reset_gesture_state()
                self._last_committed_letter = None
            return DecoderOutput(
                state=self.state,
                accepted_letter=None,
                candidate_letter=None,
                progress=0.0,
                effective_confirm_sec=self.cfg.base_confirm_sec,
                word=self.word,
                rejected_reason="no_hand",
            )

        self._last_seen_time = now

        # Uncertainty rejection -> reset confirmation so low-confidence frames do not preserve hold
        if (
            confidence < self.cfg.confidence_threshold
            or margin < self.cfg.margin_threshold
            or normalized_entropy > self.cfg.max_normalized_entropy
        ):
            if self.state in (DecoderState.COMMITTED, DecoderState.RELEASE):
                # Hand is transitioning / released after a commit
                self.state = DecoderState.RELEASE
                if (now - self._last_commit_time) >= self.cfg.release_cooldown_sec:
                    self._last_committed_letter = None
            else:
                self.state = DecoderState.TRANSITION
                self._candidate = None
                self._consistent_count = 0
            return DecoderOutput(
                state=self.state,
                accepted_letter=None,
                candidate_letter=None,
                progress=0.0,
                effective_confirm_sec=self.cfg.base_confirm_sec,
                word=self.word,
                rejected_reason="uncertain_prediction",
            )

        # Prevent immediate re-append of the exact same letter while still being held
        if self._last_committed_letter == letter and (now - self._last_commit_time) < (self.cfg.release_cooldown_sec + self.cfg.base_confirm_sec):
            # Stay in COMMITTED/RELEASE until user releases or switches sign
            self.state = DecoderState.COMMITTED
            return DecoderOutput(
                state=self.state,
                accepted_letter=None,
                candidate_letter=letter,
                progress=1.0,
                effective_confirm_sec=self.cfg.base_confirm_sec,
                word=self.word,
                rejected_reason="awaiting_release",
            )

        # New candidate or continuing candidate
        if letter != self._candidate:
            self._candidate = letter
            self._candidate_start = now
            self._consistent_count = 1
            self.state = DecoderState.CANDIDATE
            self._last_committed_letter = None
            eff = self._compute_effective_confirm_sec(confidence, margin, motion_energy)
            return DecoderOutput(
                state=self.state,
                accepted_letter=None,
                candidate_letter=letter,
                progress=0.0,
                effective_confirm_sec=eff,
                word=self.word,
                rejected_reason=None,
            )

        self._consistent_count += 1
        hold_sec = now - self._candidate_start
        eff = self._compute_effective_confirm_sec(confidence, margin, motion_energy)
        progress = min(1.0, hold_sec / max(1e-3, eff))

        if hold_sec >= eff and self._consistent_count >= self.cfg.min_consistent_frames:
            self.word += letter
            self.state = DecoderState.COMMITTED
            self._last_commit_time = now
            self._last_committed_letter = letter
            return DecoderOutput(
                state=self.state,
                accepted_letter=letter,
                candidate_letter=letter,
                progress=1.0,
                effective_confirm_sec=eff,
                word=self.word,
                rejected_reason=None,
            )

        self.state = DecoderState.CONFIRMING
        return DecoderOutput(
            state=self.state,
            accepted_letter=None,
            candidate_letter=letter,
            progress=round(progress, 4),
            effective_confirm_sec=round(eff, 4),
            word=self.word,
            rejected_reason=None,
        )

