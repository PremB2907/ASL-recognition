# Literature Search & Verification Protocol

## 1. Objective
Systematically identify and critically evaluate peer-reviewed literature relevant to `ASL-Fusion` across:
1. Static ASL alphabet recognition (CNN / transfer learning / MobileNetV2 / EfficientNet)
2. Landmark-based & skeletal hand gesture classification (MediaPipe, MLP, GCN)
3. RGB–landmark multimodal fusion and reliability/quality-gated fusion
4. Temporal gesture decoding and dynamic J/Z fingerspelling recognition
5. Signer-independent evaluation protocols and leakage prevention

## 2. Authoritative Sources & Screening Criteria
- **Databases:** IEEE Xplore, ACM Digital Library, CVF (CVPR/ICCV/WACV), Springer, Elsevier, ScienceDirect, ACL/EMNLP (for sign language benchmarks), arXiv (preprints flagged separately from peer-reviewed venues).
- **Query Strings:**
  - `("American Sign Language" OR "ASL") AND ("fingerspelling" OR "alphabet") AND ("MediaPipe" OR "landmarks")`
  - `("hand gesture" OR "sign language") AND ("multimodal fusion" OR "gating" OR "reliability") AND ("RGB" AND "skeleton")`
  - `("ASL" OR "fingerspelling") AND ("signer-independent" OR "leave-one-subject-out")`
  - `("ASL" AND ("J" OR "Z" OR "dynamic")) AND ("temporal" OR "LSTM" OR "GRU" OR "TCN")`

## 3. Verification Status
- **Status:** `PENDING_LITERATURE_VERIFICATION`
- **Integrity Rule:** No unverified DOIs, page numbers, or benchmark metrics are fabricated. All entries in `related_work.csv` and `verified_references.bib` must be verified against primary PDFs/publisher metadata before final manuscript submission.

