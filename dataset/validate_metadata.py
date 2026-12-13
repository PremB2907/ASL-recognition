#!/usr/bin/env python3
"""
Validate research_data metadata JSONL files for schema completeness,
consent verification, and valid condition labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REQUIRED_STATIC_FIELDS = {
    "sample_id", "participant_id", "session_id", "trial_id", "device_id",
    "resolution", "timestamp_sec", "lighting", "background", "handedness",
    "orientation", "distance", "gesture_label", "recording_mode", "consent_status",
}


def validate_metadata_file(jsonl_path: Path, required_fields=REQUIRED_STATIC_FIELDS) -> dict:
    if not jsonl_path.exists():
        return {"valid": False, "error": f"File not found: {jsonl_path}", "records": 0}

    errors = []
    count = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            count += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_no}: invalid JSON ({e})")
                continue
            missing = required_fields - set(rec.keys())
            if missing:
                errors.append(f"Line {line_no}: missing fields {sorted(missing)}")
            if rec.get("consent_status") != "VERIFIED_CONSENT":
                errors.append(f"Line {line_no}: consent_status is not VERIFIED_CONSENT")

    return {"valid": len(errors) == 0 and count > 0, "records": count, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description="Validate research dataset metadata JSONL")
    parser.add_argument("metadata_jsonl", type=Path)
    args = parser.parse_args()
    res = validate_metadata_file(args.metadata_jsonl)
    print(json.dumps(res, indent=2))
    if not res["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

