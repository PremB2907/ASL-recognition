# Research-Grade ASL Data Collection Protocol

## 1. Scope & Modes
- **MODE A (Static 24-Class Alphabet):** `A–I`, `K–Y` (excluding dynamic `J` and `Z`).
- **MODE B (Dynamic J/Z + Distractors):** Timestamped landmark sequences for `J`, `Z`, `STATIC_I`, `STATIC_D`, `NON_TARGET_MOTION`, `TRANSITION`, and `NO_HAND`.
- **Continuous Sequences:** Unseen phrases, repeated-letter words (`BOOK`, `HELLO`, `LETTER`, `SUCCESS`, `ASSESSMENT`), and visually similar consecutive pairs (`M/N`, `A/S/T/E`, `U/V/R/K`).

## 2. Recruitment Target (Proposed, Not Yet Achieved)
- **Proposed Target:** 15–20 participants, subject to availability, informed consent, and institutional approval.
- **Current Status:** `PENDING HUMAN DATA COLLECTION`. Only the two original authors (Prem Sudesh Baraskar, Manthan Anil Warandekar) contributed to the legacy `Data/` set, without per-image IDs.

## 3. Recording Matrix (Per Participant)
- **Lighting:** `normal`, `low_light`, `backlit`
- **Background:** `plain`, `indoor_clutter`, `visually_complex`
- **Hand Position & Distance:** `frontal`, `rotated`; `near`, `medium`, `far`
- **Separation:** Raw full frames, clean (non-overlaid) ROI crops, and 21-point landmarks are stored in separate subdirectories.

## 4. Commands
```bash
python dataset/collect_static.py --participant-id P001 --lighting normal --background plain --orientation frontal --distance medium --letter A --limit 30 --consent-verified
python dataset/collect_dynamic.py --participant-id P001 --label J --num-trials 10 --duration-sec 2.5 --consent-verified
python dataset/collect_sequences.py --participant-id P001 --phrase "BOOK HELLO" --consent-verified
python dataset/validate_metadata.py research_data/static/metadata.jsonl
```

