# Literature Novelty & Gap Matrix

## 1. Critical Assessment of Proposed Novelty
- **What is NOT novel:** Combining MediaPipe hand detection, MobileNetV2 transfer learning, and fixed-duration temporal smoothing is an established engineering pipeline and **cannot** be claimed as methodological novelty.
- **What IS already established in prior work:**
  - Gated multimodal fusion ($g = \sigma(W[z_1, z_2] + b)$) is established (e.g., Gated Multimodal Units, Arevalo et al., 2017).
  - Combining RGB crops with 21-point hand landmarks has been explored in gesture recognition literature.
- **Refined Research Question & Defensible Contribution:**
  1. **Forensic Reproducibility & Leakage Audit:** Quantifying how naive image-level splitting (18,145 cross-split near-duplicates), baked-in MediaPipe overlays (training–inference distribution shift), and unverified screenshot-table discrepancies (96.08% claimed vs. 94.57% / 5.43% micro-CER audited) distort reported ASL fingerspelling accuracy.
  2. **Explicit Quality-Conditioned Gating ($g = \sigma(W[z_v, z_g, q])$):** Conditioning multimodal fusion gates on *observable, non-fabricated* input quality indicators $q$ (sharpness, brightness, contrast, visibility, landmark availability, temporal stability, out-of-frame ratio) and evaluating whether gate weights respond meaningfully to controlled degradation.
  3. **Unified State-Machine Temporal Decoding + Scope Separation:** Separating 24-class static alphabet recognition from 26-class motion-aware fingerspelling (J/Z), and replacing ad-hoc timers with an uncertainty- and release-aware state machine.

## 2. Verification Status
- `PENDING_LITERATURE_VERIFICATION`: External DOI/bibliographic cross-checking against IEEE Xplore / ACM DL / CVF is required before final submission.

