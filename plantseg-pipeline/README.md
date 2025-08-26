# PlantSeg Pipeline (24 GB GPU, virtualenv, no notebooks)

Stage-wise, precision-first segmentation for tiny plant lesions.
- Binary baseline (precision-tilted)
- Cascaded proposal → verifier
- OOD/background gating
- Morphology + calibration
- Optional multi-class extension

## Quickstart (virtualenv)
```bash
python -m venv .venv
. .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
