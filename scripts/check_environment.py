#!/usr/bin/env python3
"""
Inspect and record actual hardware & software environment for reproducibility.
Saves report to research/evidence/hardware/environment_snapshot.json.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"UNAVAILABLE ({e})"


def main():
    import cv2
    import mediapipe as mp
    import numpy as np
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    snap = {
        "os": platform.platform(),
        "uname": run_cmd(["uname", "-a"]),
        "os_release": run_cmd(["cat", "/etc/os-release"]),
        "lscpu": run_cmd(["lscpu"]),
        "free_h": run_cmd(["free", "-h"]),
        "nvidia_smi": run_cmd(["nvidia-smi"]),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "tf_gpus": [g.name for g in gpus],
        "tf_built_with_cuda": tf.test.is_built_with_cuda(),
        "opencv_version": cv2.__version__,
        "mediapipe_version": mp.__version__,
        "numpy_version": np.__version__,
    }
    out_path = ROOT / "research" / "evidence" / "hardware" / "environment_snapshot.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=2)
    print(f"Environment snapshot saved to {out_path}")
    print(f"Python={snap['python_version']} TF={snap['tensorflow_version']} GPUs={snap['tf_gpus']} CV2={snap['opencv_version']} MP={snap['mediapipe_version']}")


if __name__ == "__main__":
    main()
