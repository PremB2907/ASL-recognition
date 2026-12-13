# Literature Novelty & Gap Matrix

## 1. Critical Assessment of Prior Art
- **What is NOT novel:**
  - Combining MediaPipe hand detection, MobileNetV2 transfer learning, and fixed-duration temporal smoothing is an established engineering pipeline.
  - Multiplicative sigmoid gating ($g = \sigma(W[z_1, z_2] + b)$) is established in Gated Multimodal Units (Arevalo et al., 2017, `10.48550/arXiv.1702.01992`).
  - RGB + skeleton multimodal fusion is established in heavyweight word-level SLR frameworks such as SAM-SLR (Jiang et al., 2021, `10.48550/arXiv.2103.08833`) and GSR-Fusion (IEEE Access, 2025, `10.1109/ACCESS.2025.3581683`), and MediaPipe + LSTM for ASL alphabets appears in Sundar & Bagyammal (2022, `10.1016/j.procs.2022.12.066`).
- **What Gap Remains (Defensible Research Hypothesis):**
  1. Heavyweight RGB+GCN+Transformer architectures (SAM-SLR, GSR-Fusion) target word-level benchmarks and are not designed for real-time edge/webcam fingerspelling with explicit CPU/GPU latency budgets.
  2. Existing lightweight ASL alphabet pipelines (e.g., MediaPipe + LSTM or MobileNetV2) rarely condition fusion gates on *explicit, observable input quality indicators* $q$ (blur, brightness, contrast, visibility, landmark availability, temporal stability, out-of-frame ratio) or evaluate under leakage-audited, signer-disjoint protocols.
  3. **Refined Hypothesis:** Conditioning a lightweight visual-geometric gate on observable quality indicators $q$ ($g = \sigma(W[z_v, z_g, q] + b)$), paired with orientation-preserving 154-D geometric features and an uncertainty-aware state-machine temporal decoder, improves robustness under real-world visual/landmark degradation while maintaining real-time throughput (TFLite XNNPACK CPU / TF GPU).

## 2. Verification Status
- `COMPLETE (10 Verified DOIs)`: All 10 primary references in `verified_references.bib` have verified DOIs/venues.
