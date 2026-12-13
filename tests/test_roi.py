import numpy as np
from core.adaptive_roi import extract_roi


def test_roi_valid_fixed_and_adaptive():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    res_fix = extract_roi(img, (100, 100, 120, 150), img_size=300, strategy="fixed_legacy")
    assert res_fix.valid
    assert res_fix.crop.shape == (300, 300, 3)

    res_adp = extract_roi(img, (100, 100, 120, 150), img_size=224, strategy="adaptive")
    assert res_adp.valid
    assert res_adp.crop.shape == (224, 224, 3)
    assert res_adp.out_of_frame_ratio == 0.0


def test_roi_boundary_and_invalid_rejection():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    # Completely outside
    assert not extract_roi(img, (300, 300, 50, 50)).valid
    # Too small
    assert not extract_roi(img, (50, 50, 5, 5)).valid
    # Empty image
    assert not extract_roi(np.zeros((0, 0, 3), dtype=np.uint8), (10, 10, 50, 50)).valid
    # Mostly out-of-frame in adaptive mode
    res = extract_roi(img, (-90, -90, 110, 110), strategy="adaptive", max_out_of_frame_ratio=0.5)
    assert not res.valid
    assert res.reason == "excessive_out_of_frame_clipping"

