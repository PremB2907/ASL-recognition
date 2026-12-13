import numpy as np
from core.motion_buffer import MotionSequenceBuffer


def test_motion_buffer_monotonic_and_sequence_tensor():
    buf = MotionSequenceBuffer(max_len=16, max_gap_sec=0.5)
    lm1 = np.zeros((21, 3), dtype=np.float32)
    lm1[9] = [0.0, 0.1, 0.0]
    assert buf.push(1.0, lm1, "Right") is True
    # Out-of-order timestamp rejected
    assert buf.push(0.9, lm1, "Right") is False

    lm2 = lm1.copy()
    lm2[0] = [0.1, 0.0, 0.0]
    lm2[8] = [0.1, 0.2, 0.0]
    assert buf.push(1.1, lm2, "Right") is True
    assert len(buf) == 2
    assert buf.compute_motion_energy() > 0.0

    seq, valid = buf.to_sequence_tensor(seq_len=16)
    assert valid == 1.0
    assert seq.shape == (16, 173)

