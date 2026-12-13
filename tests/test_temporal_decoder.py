from core.temporal_decoder import AdaptiveTemporalDecoder, DecoderConfig, DecoderState


def test_temporal_decoder_lifecycle_and_resets():
    cfg = DecoderConfig(
        confidence_threshold=0.75,
        margin_threshold=0.15,
        max_normalized_entropy=0.6,
        base_confirm_sec=0.5,
        min_confirm_sec=0.3,
        max_confirm_sec=0.8,
        adaptive_confirmation=False,
        max_frame_gap_sec=0.3,
        release_cooldown_sec=0.4,
        min_consistent_frames=3,
    )
    dec = AdaptiveTemporalDecoder(cfg)

    # Candidate -> Confirming -> Committed
    out = dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=1.0)
    assert out.state == DecoderState.CANDIDATE
    dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=1.2)
    out = dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=1.6)
    assert out.state == DecoderState.COMMITTED
    assert out.accepted_letter == "A"
    assert dec.word == "A"

    # Holding same letter should NOT append duplicate
    out = dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=1.8)
    assert out.accepted_letter is None
    assert dec.word == "A"

    # Missing hand beyond max_frame_gap_sec resets state, allowing repeated letter 'A'
    dec.update(False, None, 0.0, 0.0, 1.0, 0.0, timestamp=2.5)
    assert dec.state == DecoderState.IDLE
    dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=3.0)
    dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=3.3)
    out = dec.update(True, "A", 0.90, 0.50, 0.1, 0.0, timestamp=3.6)
    assert dec.word == "AA"

    # Low-confidence frame resets confirmation
    dec.update(True, "B", 0.90, 0.50, 0.1, 0.0, timestamp=4.0)
    out_unc = dec.update(True, "B", 0.40, 0.05, 0.8, 0.0, timestamp=4.1)
    assert out_unc.state == DecoderState.TRANSITION
    # Out-of-order timestamp rejected
    out_stale = dec.update(True, "B", 0.90, 0.50, 0.1, 0.0, timestamp=3.9)
    assert out_stale.rejected_reason == "stale_timestamp"

