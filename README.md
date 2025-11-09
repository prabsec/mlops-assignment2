# MLOps Assignment 2 — Digits (Logistic Regression)

**Dataset:** `sklearn.datasets.load_digits` (1797 samples, 64 features, 10 classes)

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # or conda env create/use
pip install -r requirements.txt
python -m src.train -c config/config.json
python -m src.inference --model artifacts/model_train.pkl --index 0
```

**Outputs (train):** prints only loss/accuracy/F1(macro) and saves `artifacts/model_train.pkl`.

## Branching flow (per assignment)
- `main` → create `classification` branch → Phase 1 (train)
- from `classification` → create `test` branch → Phase 2 (tests)

## GitHub Actions
- `train.yml`: runs on `classification` branch push.
- `test.yml`: runs on `test` branch push.
- `inference.yml`: manual check (workflow_dispatch).
# mlops-assignment2
