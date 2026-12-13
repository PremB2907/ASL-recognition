#!/usr/bin/env python3
"""
Evaluate temporal decoding methods on recorded fingerspelling sequences.
Reports PENDING_SEQUENCE_RECORDINGS if research_data/sequences/metadata.jsonl
does not exist, or runs --smoke-test on synthetic unit-test fixtures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.temporal_decoder import AdaptiveTemporalDecoder, DecoderConfig


def levenshtein_ops(ref: str, hyp: str):
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m], dp[n][m] / max(1, n)


def main():
    parser = argparse.ArgumentParser(description="Evaluate sequence-level temporal decoding")
    parser.add_argument("--metadata", type=Path, default=ROOT / "research_data" / "sequences" / "metadata.jsonl")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        dec = AdaptiveTemporalDecoder(DecoderConfig(base_confirm_sec=0.5, min_confirm_sec=0.3, min_consistent_frames=2))
        t = 0.0
        for ch in ["B", "O", "O", "K"]:
            for _ in range(8):
                dec.update(True, ch, 0.92, 0.40, 0.1, 0.05, timestamp=t)
                t += 0.1
            # Release gap between letters (especially repeated 'O')
            for _ in range(7):
                dec.update(False, None, 0.0, 0.0, 1.0, 0.0, timestamp=t)
                t += 0.1
        dist, cer = levenshtein_ops("BOOK", dec.word)
        print(json.dumps({"smoke_test": True, "target": "BOOK", "decoded": dec.word, "edit_distance": dist, "cer": cer}, indent=2))
        return

    if not args.metadata.exists():
        print(json.dumps({
            "status": "PENDING_SEQUENCE_RECORDINGS",
            "reason": f"{args.metadata} not found. Sequence evaluation requires held-out continuous phrase recordings.",
        }, indent=2))
        raise SystemExit(2)


if __name__ == "__main__":
    main()

