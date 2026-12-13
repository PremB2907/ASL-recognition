# Historical Pangram Verification Report

## 1. Scope & Methodology
- **Reference Pangram:** `THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG` (35 characters without spaces, segmented as `THEQUICKBROWN`, `FOXJUMPSOVER`, `THELAZYDOG`).
- **Evidence Audited:** 20 historical trials (10 per PDF, 60 segments, 700 total reference characters).
- **Transcription Method:** Every trial screenshot was rendered to PNG at 150 DPI via `pdftoppm` and visually transcribed, bypassing the summary tables inside the PDFs.
- **Alignment:** Levenshtein edit distance (substitutions $S$, insertions $I$, deletions $D$) with $\text{CER} = (S + I + D) / N_{\text{ref}}$.

## 2. Verified Quantitative Results

| Evidence Source | Trials | Exact Trial Matches | Ref Chars | Substitutions | Insertions | Deletions | Total Edits | CER | 1 - CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `device_a_original.pdf` | 10 | 2 (20.0%) | 350 | 15 | 1 | 0 | 16 | 4.57% | 95.43% |
| `device_b_original.pdf` | 10 | 2 (20.0%) | 350 | 22 | 0 | 0 | 22 | 6.29% | 93.71% |
| **Combined (Micro-Avg)** | **20** | **4 (20.0%)** | **700** | **37** | **1** | **0** | **38** | **5.43%** | **94.57%** |

- **Macro-averaged per-character metrics (26 letters):**
  - Macro Recall: **94.31%**
  - Macro Precision: **94.04%**
  - Macro F1: **93.94%**

## 3. Discrepancy Investigation vs. Historical Claim (96.08%)
1. **Unreported Errors in `device_b_original.pdf`:** The prose inside `device_b_original.pdf` (pages 10–11) states that only 7 misclassifications occurred (claiming 98.0% accuracy). Direct inspection of the 10 trial screenshots in pages 1–5 reveals **22** character substitutions (e.g., Trial 1 alone contains 7 errors across `AHEQUICKBBOWN`, `FOXJUMPSOVEB`, and `AHELAMYFOP`).
2. **False-Positive vs. False-Negative Conflation:** The PDF summary tables penalize predicted characters for errors on different ground-truth letters (e.g., reducing `A` accuracy to 95% because `T` was misclassified as `A` in `THE -> AHE`), and miscount multi-occurrence denominators (e.g., `R` occurs 20 times across 10 trials, not 10).
3. **Insertion in `device_a_original.pdf`:** Trial 10 (`THEQUICKBRVVON` vs `THEQUICKBROWN`) has an extra character (edit distance 3), which fixed-length character matching fails to capture.
4. **Conclusion:** The historical **96.08%** figure is retained strictly as an **unverified historical claim**. The independently audited screenshot-derived character accuracy ($1 - \text{CER}$) is **94.57%** (micro-CER **5.43%**), with only **20.0%** exact pangram trial match rate.

