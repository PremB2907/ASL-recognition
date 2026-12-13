# Historical Pangram Evidence Audit

This directory contains the unmodified original experimental PDFs and their independent forensic audit.

## Files
- `device_a_original.pdf`: Exact copy of `/home/prem/Downloads/IJIT JOURNAL PAPER -1.pdf` (SHA-256 verified)
- `device_b_original.pdf`: Exact copy of `/home/prem/Downloads/IJIT JOURNAL PAPER .pdf` (SHA-256 verified)
- `checksums.sha256`: SHA-256 checksums of both evidence PDFs
- `transcriptions.csv`: Segment-level transcriptions (60 segments across 20 trials) verified directly from rendered PDF screenshots
- `trial_metrics.csv`: Per-trial CER, edit operations, and exact match status
- `per_character_metrics.csv`: Per-character TP, FN, FP, recall, precision, and F1 (distinguishing false positives from false negatives)
- `error_analysis.json`: Machine-readable aggregate metrics and discrepancy notes
- `verification_report.md`: Full forensic audit report

## Important Caveats
- The labels `device_a` and `device_b` are neutral evidence identifiers; hardware specifications are not inferred from filenames.
- These historical trials do not demonstrate dynamic motion recognition (J/Z) or signer-independent generalization.

