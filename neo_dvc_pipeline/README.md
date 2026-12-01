# NEO Hazard Modular DVC + MLflow Pipeline

Modular MLOps pipeline for the NASA Near-Earth Objects (`neo.csv`) binary classification project, structured with DVC stages, Optuna tuning, MLflow tracking, automated multi-criteria champion selection, Streamlit serving, Docker packaging, and GitHub Actions CI/CD.

## Structure

- `src/data_ingestion.py` — Validates `data/raw/neo.csv`, drops non-predictive identifier/constant columns (`id`, `name`, `orbiting_body`, `sentry_object`), normalizes `hazardous` to `0`/`1`, and writes `data/ingested/neo.csv`.
- `src/data_preprocessing.py` — Removes exact duplicate rows and creates stratified `train.csv` / `test.csv` splits.
- `src/feature_engineering.py` — Extracts the 5 measured physical features (`est_diameter_min`, `est_diameter_max`, `relative_velocity`, `miss_distance`, `absolute_magnitude`) into `X_train`, `X_test`, `y_train`, `y_test`.
- `src/model_building.py` — Tunes 6 classifiers (`LogisticRegression`, `DecisionTree`, `RandomForest`, `KNN`, `LinearSVM`, `GradientBoosting`) with Optuna + SMOTE + MLflow, measures size/latency/F1-gap criteria, and selects `models/model.pkl`.
- `src/model_evaluation.py` — Evaluates the champion and candidate models on the untouched test set and writes `reports/metrics.json` and `reports/evaluation_details.json`.
- `dvc.yaml` & `params.yaml` — Reproducible 5-stage pipeline definition and hyperparameters.
- `app.py` & `Dockerfile` — Streamlit UI and container definition.
- `.github/workflows/main.yaml` — Automated DVC training, quality gate, and Docker build/smoke-test workflow.

## Quick Start

```bash
cd neo_dvc_pipeline
pip install -r requirements-dvc.txt
dvc repro
dvc metrics show
streamlit run app.py
```
