PY=python

venv:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

# Stage-0 audit (script arrives in Batch 2)
audit:
	. .venv/bin/activate && $(PY) scripts/stage0_audit.py --config configs/stage0_audit.yaml

# Stage-1 training (scripts arrive in Batch 4)
train-binary:
	. .venv/bin/activate && $(PY) scripts/stage1_train_binary.py --config configs/stage1_binary_precise.yaml

# Eval (script arrives in Batch 5)
eval:
	. .venv/bin/activate && $(PY) scripts/eval_metrics.py --config configs/data.yaml --split val --pred experiments/stage1_binary/val_samples/preds_val
