# Data Handling & Privacy Protocol

1. **Anonymization:** All new recordings must use pseudonymous `participant_id` codes (`P001`, `P002`, ...). Mapping tables linking real names to `participant_id` must be stored offline outside the Git repository.
2. **Git Exclusion:** `research_data/`, raw participant frames, private consent forms, and identifiable metadata are excluded via `.gitignore` and must never be pushed to GitHub.
3. **Clean Separation:** Raw frames, clean ROI crops, and landmarks are stored separately. MediaPipe overlays must never be drawn onto saved training/evaluation images.
4. **Split Integrity:** Participant-disjoint splitting (Protocol C) is mandatory once $\ge 3$ participants are recorded; validation and test participants remain strictly disjoint from training.

