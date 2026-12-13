import pandas as pd
from dataset.build_capture_groups import build_capture_groups
from dataset.generate_splits import generate_protocol_b, generate_protocol_c
from dataset.validate_splits import validate_split_df


def test_capture_group_and_participant_isolation():
    rows = []
    for p_idx, pid in enumerate(["P001", "P002", "P003"]):
        for cls in ["A", "B"]:
            for k in range(3):
                rows.append({
                    "image_id": f"{pid}_{cls}_{k}",
                    "class_label": cls,
                    "timestamp_sec": float(p_idx * 100 + k * 0.1),
                    "sha256": f"sha_{pid}_{cls}_{k}",
                    "participant_id": pid,
                })
    df = pd.DataFrame(rows)
    near_dups = pd.DataFrame([
        {"image_a": "P001_A_0", "image_b": "P001_A_2", "same_class": True}
    ])
    grouped = build_capture_groups(df, near_dups, gap_threshold_sec=1.0)
    split_b, _ = generate_protocol_b(grouped, seed=42)
    res_b = validate_split_df(split_b, near_dups_df=near_dups, require_group_isolation=True)
    assert res_b["valid"]

    split_c, rep_c = generate_protocol_c(grouped, seed=42)
    assert rep_c["status"] == "OK"
    res_c = validate_split_df(split_c, require_group_isolation=False, require_participant_isolation=True)
    assert res_c["valid"]

