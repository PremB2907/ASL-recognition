PYTHON := ./venv/bin/python

.PHONY: setup audit audit-pangram audit-dataset extract-landmarks splits validate-new-dataset train-baselines train-fusion train-motion ablation robustness sequences benchmark-cpu benchmark-gpu benchmark-pipeline tflite-parity report test serve

setup:
	bash scripts/setup_environment.sh

audit: audit-pangram audit-dataset extract-landmarks

audit-pangram:
	$(PYTHON) scripts/audit_pangram.py

audit-dataset:
	$(PYTHON) scripts/audit_dataset.py
	$(PYTHON) scripts/detect_duplicates.py
	$(PYTHON) scripts/analyze_capture_sessions.py

extract-landmarks:
	$(PYTHON) scripts/extract_landmarks.py

splits:
	$(PYTHON) dataset/build_manifest.py
	$(PYTHON) dataset/build_capture_groups.py
	$(PYTHON) dataset/generate_splits.py --seed 42
	$(PYTHON) dataset/validate_splits.py research/protocols/split_protocol_b_seed42.csv

validate-new-dataset:
	$(PYTHON) dataset/validate_new_dataset.py --profile pilot

tflite-parity:
	$(PYTHON) experiments/verify_tflite_parity.py

train-baselines:
	$(PYTHON) experiments/train_baselines.py --split-csv research/protocols/split_protocol_a_seed42.csv --seeds 42

train-fusion:
	$(PYTHON) experiments/train_fusion.py

train-motion:
	$(PYTHON) experiments/train_motion.py

ablation:
	$(PYTHON) experiments/run_ablation.py --split-csv research/protocols/split_protocol_a_seed42.csv --seed 42

robustness:
	$(PYTHON) experiments/evaluate_robustness.py

sequences:
	$(PYTHON) experiments/evaluate_sequences.py

benchmark-cpu:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) experiments/benchmark_cpu.py

benchmark-gpu:
	$(PYTHON) experiments/benchmark_gpu.py

benchmark-pipeline:
	$(PYTHON) experiments/benchmark_pipeline.py
	$(PYTHON) experiments/benchmark_browser.py

report:
	$(PYTHON) scripts/generate_research_report.py

test:
	$(PYTHON) -m pytest -v

serve:
	$(PYTHON) app.py

