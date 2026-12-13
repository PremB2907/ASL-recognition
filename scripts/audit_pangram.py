#!/usr/bin/env python3
"""
Forensic audit of historical pangram recognition trials from:
- research/evidence/pangram/device_a_original.pdf
- research/evidence/pangram/device_b_original.pdf

Computes Levenshtein alignment, CER, exact sequence match rate,
per-character precision/recall/F1 (distinguishing FP from FN),
and compares against historical claimed figures.
"""

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PANGRAM_DIR = ROOT / "research" / "evidence" / "pangram"

SEGMENTS_REF = {
    1: "THEQUICKBROWN",
    2: "FOXJUMPSOVER",
    3: "THELAZYDOG",
}

# Visually verified transcriptions from rendered PDF screenshot pages
TRANSCRIPTIONS = [
    # Device A (device_a_original.pdf)
    ("device_a", "device_a_original.pdf", 1, 1, 1, "THEQUICKBROWT"),
    ("device_a", "device_a_original.pdf", 1, 1, 2, "FOXJUMPSOVER"),
    ("device_a", "device_a_original.pdf", 1, 1, 3, "THELAXYDOG"),
    ("device_a", "device_a_original.pdf", 1, 2, 1, "THEQUICKBROWN"),
    ("device_a", "device_a_original.pdf", 1, 2, 2, "FOXYUMPSOVER"),
    ("device_a", "device_a_original.pdf", 1, 2, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 2, 3, 1, "THEQKICKBROWN"),
    ("device_a", "device_a_original.pdf", 2, 3, 2, "FOXJUMPSOVER"),
    ("device_a", "device_a_original.pdf", 2, 3, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 2, 4, 1, "THEQKICKBROWT"),
    ("device_a", "device_a_original.pdf", 2, 4, 2, "FOXJUMPSOVER"),
    ("device_a", "device_a_original.pdf", 2, 4, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 3, 5, 1, "THEQUICKBROWN"),
    ("device_a", "device_a_original.pdf", 3, 5, 2, "FOXYUMPSOVER"),
    ("device_a", "device_a_original.pdf", 3, 5, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 3, 6, 1, "THEQUICKBROWN"),
    ("device_a", "device_a_original.pdf", 3, 6, 2, "FOXJUMPSOVER"),
    ("device_a", "device_a_original.pdf", 3, 6, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 3, 7, 1, "AHEQUICKBROWT"),
    ("device_a", "device_a_original.pdf", 4, 7, 2, "FOXYUMPSOVER"),
    ("device_a", "device_a_original.pdf", 4, 7, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 4, 8, 1, "THEQUICKBROWN"),
    ("device_a", "device_a_original.pdf", 4, 8, 2, "FOXJUMPSOVER"),
    ("device_a", "device_a_original.pdf", 4, 8, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 4, 9, 1, "THEQUICKBROWN"),
    ("device_a", "device_a_original.pdf", 4, 9, 2, "FOXKUMPSOVER"),
    ("device_a", "device_a_original.pdf", 5, 9, 3, "THELAZYDOG"),
    ("device_a", "device_a_original.pdf", 5, 10, 1, "THEQUICKBRVVON"),
    ("device_a", "device_a_original.pdf", 5, 10, 2, "FOXJUMPSOVAR"),
    ("device_a", "device_a_original.pdf", 5, 10, 3, "THELAZYKOG"),
    # Device B (device_b_original.pdf)
    ("device_b", "device_b_original.pdf", 1, 1, 1, "AHEQUICKBBOWN"),
    ("device_b", "device_b_original.pdf", 1, 1, 2, "FOXJUMPSOVEB"),
    ("device_b", "device_b_original.pdf", 1, 1, 3, "AHELAMYFOP"),
    ("device_b", "device_b_original.pdf", 1, 2, 1, "AHEPUICKBBOWN"),
    ("device_b", "device_b_original.pdf", 1, 2, 2, "FOXJUMPSOVEU"),
    ("device_b", "device_b_original.pdf", 1, 2, 3, "AHELAZYDOG"),
    ("device_b", "device_b_original.pdf", 2, 3, 1, "AHEQUICVBROWN"),
    ("device_b", "device_b_original.pdf", 2, 3, 2, "FOXJUMPSOVER"),
    ("device_b", "device_b_original.pdf", 2, 3, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 2, 4, 1, "THEQUICKBROWQ"),
    ("device_b", "device_b_original.pdf", 2, 4, 2, "FOXJUMPSOVER"),
    ("device_b", "device_b_original.pdf", 2, 4, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 3, 5, 1, "THEQUJCRBROWN"),
    ("device_b", "device_b_original.pdf", 3, 5, 2, "FOXJUNPSOVER"),
    ("device_b", "device_b_original.pdf", 3, 5, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 3, 6, 1, "THEQUACKBROWN"),
    ("device_b", "device_b_original.pdf", 3, 6, 2, "FOXJUNPSOVER"),
    ("device_b", "device_b_original.pdf", 3, 6, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 4, 7, 1, "THEQUJCKBROWN"),
    ("device_b", "device_b_original.pdf", 4, 7, 2, "FOXJUMPSOVER"),
    ("device_b", "device_b_original.pdf", 4, 7, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 4, 8, 1, "THEQUICKBROWN"),
    ("device_b", "device_b_original.pdf", 4, 8, 2, "FOXJUMPSOVER"),
    ("device_b", "device_b_original.pdf", 4, 8, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 4, 9, 1, "THEQUICKBROWN"),
    ("device_b", "device_b_original.pdf", 5, 9, 2, "FOXJUMPSOVER"),
    ("device_b", "device_b_original.pdf", 5, 9, 3, "THELAZYDOG"),
    ("device_b", "device_b_original.pdf", 5, 10, 1, "THEQUICRBROWN"),
    ("device_b", "device_b_original.pdf", 5, 10, 2, "FOXJUMPSOVER"),
    ("device_b", "device_b_original.pdf", 5, 10, 3, "THELAZYDOG"),
]


def levenshtein_align(ref: str, hyp: str):
    """
    Compute Levenshtein edit distance and optimal alignment operations
    between reference string `ref` and hypothesis string `hyp`.
    Returns: (subs, ins, dels, edit_dist, ops)
    where ops is a list of (op_type, ref_char_or_None, hyp_char_or_None).
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = ("D", i - 1, 0)
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = ("I", 0, j - 1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = ("M", i - 1, j - 1)
            else:
                choices = [
                    (dp[i - 1][j - 1] + 1, "S", i - 1, j - 1),
                    (dp[i - 1][j] + 1, "D", i - 1, j),
                    (dp[i][j - 1] + 1, "I", i, j - 1),
                ]
                best = min(choices, key=lambda x: x[0])
                dp[i][j] = best[0]
                back[i][j] = (best[1], best[2], best[3])

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        op, pi, pj = back[i][j]
        if op in ("M", "S"):
            ops.append((op, ref[pi], hyp[pj]))
        elif op == "D":
            ops.append(("D", ref[pi], None))
        elif op == "I":
            ops.append(("I", None, hyp[pj]))
        i, j = pi, pj
    ops.reverse()

    subs = sum(1 for o, _, _ in ops if o == "S")
    ins = sum(1 for o, _, _ in ops if o == "I")
    dels = sum(1 for o, _, _ in ops if o == "D")
    return subs, ins, dels, dp[n][m], ops


def main():
    PANGRAM_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write transcriptions.csv
    trans_rows = []
    trial_agg = defaultdict(lambda: {"ref_chars": 0, "subs": 0, "ins": 0, "dels": 0, "edits": 0, "exact_segs": 0, "segs": 0})
    device_agg = defaultdict(lambda: {"ref_chars": 0, "subs": 0, "ins": 0, "dels": 0, "edits": 0, "exact_trials": 0, "trials": 0})

    char_tp = Counter()
    char_fn = Counter()
    char_fp = Counter()
    char_support = Counter()
    confusion_counts = Counter()

    for device_id, pdf_name, page_num, trial_id, seg_id, pred_text in TRANSCRIPTIONS:
        ref_text = SEGMENTS_REF[seg_id]
        subs, ins, dels, edits, ops = levenshtein_align(ref_text, pred_text)
        trans_rows.append({
            "device_id": device_id,
            "evidence_pdf": pdf_name,
            "page_number": page_num,
            "trial_id": trial_id,
            "segment_id": seg_id,
            "reference_text": ref_text,
            "predicted_text": pred_text,
            "ref_length": len(ref_text),
            "pred_length": len(pred_text),
            "substitutions": subs,
            "insertions": ins,
            "deletions": dels,
            "edit_distance": edits,
            "exact_match": ref_text == pred_text,
            "verification_status": "MANUALLY_VERIFIED_FROM_RENDERED_SCREENSHOT",
        })

        t_key = (device_id, trial_id)
        trial_agg[t_key]["ref_chars"] += len(ref_text)
        trial_agg[t_key]["subs"] += subs
        trial_agg[t_key]["ins"] += ins
        trial_agg[t_key]["dels"] += dels
        trial_agg[t_key]["edits"] += edits
        trial_agg[t_key]["exact_segs"] += int(ref_text == pred_text)
        trial_agg[t_key]["segs"] += 1

        for op, r_ch, h_ch in ops:
            if op == "M":
                char_support[r_ch] += 1
                char_tp[r_ch] += 1
            elif op == "S":
                char_support[r_ch] += 1
                char_fn[r_ch] += 1
                char_fp[h_ch] += 1
                confusion_counts[f"{r_ch}->{h_ch}"] += 1
            elif op == "D":
                char_support[r_ch] += 1
                char_fn[r_ch] += 1
                confusion_counts[f"{r_ch}-><DEL>"] += 1
            elif op == "I":
                char_fp[h_ch] += 1
                confusion_counts[f"<INS>->{h_ch}"] += 1

    with open(PANGRAM_DIR / "transcriptions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trans_rows)

    # 2. Write trial_metrics.csv
    trial_rows = []
    for (device_id, trial_id) in sorted(trial_agg.keys()):
        d = trial_agg[(device_id, trial_id)]
        cer = d["edits"] / d["ref_chars"]
        exact_trial = (d["edits"] == 0)
        trial_rows.append({
            "device_id": device_id,
            "trial_id": trial_id,
            "ref_chars": d["ref_chars"],
            "substitutions": d["subs"],
            "insertions": d["ins"],
            "deletions": d["dels"],
            "edit_distance": d["edits"],
            "cer": round(cer, 6),
            "char_accuracy_1_minus_cer": round(max(0.0, 1.0 - cer), 6),
            "exact_segments": d["exact_segs"],
            "exact_trial_match": exact_trial,
        })
        device_agg[device_id]["ref_chars"] += d["ref_chars"]
        device_agg[device_id]["subs"] += d["subs"]
        device_agg[device_id]["ins"] += d["ins"]
        device_agg[device_id]["dels"] += d["dels"]
        device_agg[device_id]["edits"] += d["edits"]
        device_agg[device_id]["trials"] += 1
        device_agg[device_id]["exact_trials"] += int(exact_trial)

    with open(PANGRAM_DIR / "trial_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    # 3. Write per_character_metrics.csv
    char_rows = []
    alphabet = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    recalls, precisions, f1s = [], [], []
    for ch in alphabet:
        tp = char_tp[ch]
        fn = char_fn[ch]
        fp = char_fp[ch]
        sup = char_support[ch]
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)
        char_rows.append({
            "character": ch,
            "reference_support": sup,
            "tp": tp,
            "fn_missed_or_sub": fn,
            "fp_spurious_or_sub": fp,
            "recall": round(rec, 6),
            "precision": round(prec, 6),
            "f1_score": round(f1, 6),
        })

    with open(PANGRAM_DIR / "per_character_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(char_rows[0].keys()))
        writer.writeheader()
        writer.writerows(char_rows)

    # 4. Aggregate metrics & error_analysis.json
    total_ref = sum(v["ref_chars"] for v in device_agg.values())
    total_edits = sum(v["edits"] for v in device_agg.values())
    total_subs = sum(v["subs"] for v in device_agg.values())
    total_ins = sum(v["ins"] for v in device_agg.values())
    total_dels = sum(v["dels"] for v in device_agg.values())
    total_exact_trials = sum(v["exact_trials"] for v in device_agg.values())
    total_trials = sum(v["trials"] for v in device_agg.values())

    combined_cer = total_edits / total_ref
    summary = {
        "audit_scope": "20 historical pangram trials (10 per PDF), 700 reference characters",
        "historical_claimed_combined_accuracy_pct": 96.08,
        "historical_claim_status": "UNVERIFIED_HISTORICAL_CLAIM_DISCREPANCY_FOUND",
        "devices": {},
        "combined": {
            "trials": total_trials,
            "exact_sequence_matches": total_exact_trials,
            "exact_sequence_match_rate": round(total_exact_trials / total_trials, 6),
            "reference_chars": total_ref,
            "substitutions": total_subs,
            "insertions": total_ins,
            "deletions": total_dels,
            "total_edit_distance": total_edits,
            "micro_cer": round(combined_cer, 6),
            "char_accuracy_1_minus_cer": round(1.0 - combined_cer, 6),
            "macro_recall": round(sum(recalls) / len(recalls), 6),
            "macro_precision": round(sum(precisions) / len(precisions), 6),
            "macro_f1": round(sum(f1s) / len(f1s), 6),
        },
        "confusion_counts": dict(confusion_counts.most_common()),
        "discrepancy_notes": [
            "device_b_original.pdf prose claims 7 errors (98.0% accuracy), whereas direct inspection of its 10 trial screenshots reveals 22 substitutions (6.29% CER, 93.71% character accuracy).",
            "device_a_original.pdf screenshot TEST 10 contains an edit distance of 3 in THEQUICKBRVVON vs THEQUICKBROWN (plus 2 edits in the other segments), yielding 15 substitutions + 1 insertion = 16 edits across 350 reference characters (4.57% CER, 95.43% 1-CER).",
            "PDF summary tables conflate false positives with false negatives (e.g., penalizing 'A' when 'T' was misclassified as 'A' in THE->AHE) and miscount multi-occurrence denominators (e.g., R has 20 occurrences across 10 trials, not 10).",
        ],
    }

    for dev_id, d in sorted(device_agg.items()):
        cer = d["edits"] / d["ref_chars"]
        summary["devices"][dev_id] = {
            "trials": d["trials"],
            "exact_sequence_matches": d["exact_trials"],
            "exact_sequence_match_rate": round(d["exact_trials"] / d["trials"], 6),
            "reference_chars": d["ref_chars"],
            "substitutions": d["subs"],
            "insertions": d["ins"],
            "deletions": d["dels"],
            "edit_distance": d["edits"],
            "cer": round(cer, 6),
            "char_accuracy_1_minus_cer": round(1.0 - cer, 6),
        }

    with open(PANGRAM_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
