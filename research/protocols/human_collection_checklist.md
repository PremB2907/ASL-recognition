# Human Data Collection Checklist (`ASL-Fusion`)

## Pre-Collection Setup
- [ ] Review [participant_consent_template.md](file:///home/prem/Prem%20Projects/ASL%20recognition/research/protocols/participant_consent_template.md) and obtain signed offline consent for each participant.
- [ ] Assign an anonymous `participant_id` (`P001`, `P002`, ...) and keep the name-to-ID mapping offline outside the Git repository.
- [ ] Verify `research_data/` is excluded in `.gitignore`.
- [ ] Start the unified collection dashboard:
  ```bash
  ./venv/bin/python dataset/collection_dashboard.py
  ```
  (Open `http://127.0.0.1:5050` in Chrome/Firefox.)

## Per-Participant Recording Checklist
- [ ] **Static 24-Class Alphabet (`A–I`, `K–Y`):** Record at least 10–15 clean samples per letter across:
  - Lighting: `normal`, `low_light`, `backlit`
  - Background: `plain`, `indoor_clutter`, `visually_complex`
  - Orientation & Distance: `frontal`, `rotated`; `near`, `medium`, `far`
- [ ] **Dynamic `J`/`Z` & Distractors:** Record at least 10 trials each of `J`, `Z`, `STATIC_I`, `STATIC_D`, `NON_TARGET_MOTION`, `TRANSITION`, and `NO_HAND`.
- [ ] **Continuous Fingerspelling Sequences:** Record held-out phrases including repeated-letter words (`BOOK`, `HELLO`, `LETTER`, `SUCCESS`, `ASSESSMENT`, `THEQUICKBROWN`).

## Post-Collection Quality & Split Validation
- [ ] Verify zero baked-in MediaPipe overlays in `research_data/static/raw_frames/` and `roi_crops/`.
- [ ] Verify metadata completeness and consent flags:
  ```bash
  ./venv/bin/python dataset/validate_metadata.py research_data/static/metadata.jsonl
  ```
- [ ] Generate participant-disjoint Protocol C splits (requires $\ge 3$ participants) and validate zero participant/session leakage via `dataset/validate_splits.py`.

