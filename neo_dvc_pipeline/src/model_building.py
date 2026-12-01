"""Model building with Optuna tuning, MLflow tracking, and multi-criteria champion selection.

Step 1  Tune all six classifiers (Optuna search + stratified CV on training data).
Step 2  Fit each tuned model on full X_train and measure six criteria:
        model size (MB), fit time (s), single-row prediction latency (ms),
        training F1 (%), validation F1 (%), F1 train/val gap (pp), plus accuracy metrics.
Step 3  Apply selection rules:
        - overfitting gap strictly below the configured threshold
        - higher validation F1 preferred (within tolerance = finalists)
        - smaller model size / lower training time / lower prediction latency preferred
Step 4  Select the champion automatically and write models/model.pkl and reports/.

The test set is NEVER read here. Final evaluation happens in model_evaluation.py.
"""
from pathlib import Path
import json
import os
import shutil
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"
TARGET = "hazardous"

MODEL_NAMES = [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "KNN",
    "LinearSVM",
    "GradientBoosting",
]
DISPLAY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
    "KNN": "KNN",
    "LinearSVM": "Linear SVM",
    "GradientBoosting": "Gradient Boosting",
}


def suggest_params(model_name: str, trial: optuna.Trial) -> tuple[str, dict]:
    """Sample scaler type and estimator hyperparameters for an Optuna trial."""
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])

    if model_name == "LogisticRegression":
        params = {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "solver": "liblinear",
            "max_iter": 1500,
        }
    elif model_name == "DecisionTree":
        params = {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
    elif model_name == "RandomForest":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 180, step=20),
            "max_depth": trial.suggest_int("max_depth", 4, 25),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.7]),
        }
    elif model_name == "KNN":
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 15, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    elif model_name == "LinearSVM":
        params = {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "max_iter": 3000,
        }
    elif model_name == "GradientBoosting":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 160, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scaler_type, params


def _build_estimator(model_name: str, params: dict, random_state: int):
    """Instantiate the scikit-learn classifier for the given model name and parameters."""
    if model_name == "LogisticRegression":
        return LogisticRegression(**params, class_weight="balanced", random_state=random_state)
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(**params, class_weight="balanced", random_state=random_state)
    if model_name == "RandomForest":
        return RandomForestClassifier(**params, class_weight="balanced", n_jobs=-1, random_state=random_state)
    if model_name == "KNN":
        return KNeighborsClassifier(**params, n_jobs=-1)
    if model_name == "LinearSVM":
        return LinearSVC(**params, class_weight="balanced", random_state=random_state)
    if model_name == "GradientBoosting":
        return GradientBoostingClassifier(**params, random_state=random_state)
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(
    model_name: str,
    params: dict,
    scaler_type: str,
    random_state: int,
    use_smote: bool = True,
    smote_k: int = 3,
):
    """Build a leakage-safe preprocessing (+ optional SMOTE) and classifier pipeline."""
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    estimator = _build_estimator(model_name, params, random_state)

    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state, k_neighbors=smote_k)))
        steps.append(("model", estimator))
        return ImbPipeline(steps)

    steps.append(("model", estimator))
    return SkPipeline(steps)


def fit_with_timing(
    model_name: str,
    params: dict,
    scaler_type: str,
    X: pd.DataFrame,
    y: pd.Series,
    repeats: int,
    random_state: int,
    use_smote: bool,
    smote_k: int,
):
    """Fit the final pipeline `repeats` times; return last fitted model and median fit time (s)."""
    times = []
    pipeline = None
    for _ in range(max(1, repeats)):
        pipeline = build_pipeline(
            model_name, params, scaler_type, random_state, use_smote=use_smote, smote_k=smote_k
        )
        start = time.perf_counter()
        pipeline.fit(X, y)
        times.append(time.perf_counter() - start)
    return pipeline, float(np.median(times))


def measure_prediction_ms(model, X: pd.DataFrame, n_samples: int, repeats: int, seed: int) -> float:
    """Measure median single-row prediction latency (ms) on training rows only."""
    sample = X.sample(n=min(n_samples, len(X)), random_state=seed)
    rows = [sample.iloc[[i]] for i in range(len(sample))]

    for row in rows[:3]:
        model.predict(row)

    per_repeat_ms = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        for row in rows:
            model.predict(row)
        per_repeat_ms.append((time.perf_counter() - start) / len(rows) * 1000.0)
    return float(np.median(per_repeat_ms))


def file_size_mb(path: Path) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def _normalise(values: dict[str, float]) -> dict[str, float]:
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def select_champion(results: dict, cfg: dict) -> tuple[str, str, bool, list[str]]:
    """Apply multi-criteria selection rules and annotate `results` in-place."""
    gap_limit = float(cfg["max_score_gap_pct"])
    tolerance = float(cfg["score_tolerance_pct"])
    weights = cfg["weights"]

    for r in results.values():
        r["eligible"] = bool(r["f1_gap_pct"] < gap_limit)

    eligible = {n: r for n, r in results.items() if r["eligible"]}
    fallback_used = False

    if not eligible:
        mode = cfg.get("fallback_if_none_eligible", "smallest_gap")
        if mode == "error":
            raise RuntimeError(f"No model has an F1 gap strictly below {gap_limit}%.")
        warnings.warn("No eligible model; falling back to smallest F1 gap.")
        fallback_used = True
        eligible = {n: r for n, r in results.items()}

    best_val = max(r["validation_f1_pct"] for r in eligible.values())
    if fallback_used:
        smallest_gap = min(r["f1_gap_pct"] for r in eligible.values())
        finalists = {
            n: r for n, r in eligible.items() if r["f1_gap_pct"] - smallest_gap < 1e-9
        }
    else:
        finalists = {
            n: r
            for n, r in eligible.items()
            if best_val - r["validation_f1_pct"] <= tolerance + 1e-9
        }

    norm_size = _normalise({n: r["model_size_mb"] for n, r in finalists.items()})
    norm_train = _normalise({n: r["training_time_seconds"] for n, r in finalists.items()})
    norm_pred = _normalise({n: r["prediction_time_ms"] for n, r in finalists.items()})

    for n, r in finalists.items():
        r["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[n]
            + weights["training_time_seconds"] * norm_train[n]
            + weights["prediction_time_ms"] * norm_pred[n]
        )

    ranked = sorted(
        finalists,
        key=lambda n: (
            round(finalists[n]["selection_cost"], 12),
            -finalists[n]["validation_f1_pct"],
            n,
        ),
    )
    champion = ranked[0]

    for n, r in results.items():
        if n == champion:
            r["status"] = "champion"
        elif n in finalists:
            r["status"] = "finalist_runner_up"
        elif r["eligible"]:
            r["status"] = "eligible_but_below_score_tolerance"
        else:
            r["status"] = f"rejected_f1_gap_>={gap_limit}%"

    for rank, n in enumerate(ranked, start=1):
        results[n]["finalist_rank"] = rank

    explanation = (
        f"{DISPLAY_NAMES[champion]} selected: "
        f"{'no model met the gap rule, so smallest gap was used' if fallback_used else f'passed F1 gap rule (< {gap_limit}%)'}; "
        f"{len(finalists)} finalist(s) within {tolerance} pp of best validation F1 "
        f"({best_val:.2f}%); lowest weighted size/train-time/predict-time cost."
    )
    return champion, explanation, fallback_used, ranked


def write_comparison_reports(results: dict, champion: str) -> pd.DataFrame:
    """Write reports/model_comparison.csv and reports/model_comparison.md."""
    rows = []
    for name in MODEL_NAMES:
        r = results[name]
        rows.append(
            {
                "Model": DISPLAY_NAMES[name],
                "Size MB": round(r["model_size_mb"], 4),
                "Train time s": round(r["training_time_seconds"], 4),
                "Predict ms": round(r["prediction_time_ms"], 4),
                "Train F1 %": round(r["training_f1_pct"], 2),
                "Val F1 %": round(r["validation_f1_pct"], 2),
                "F1 Gap %": round(r["f1_gap_pct"], 2),
                "Train Acc %": round(r["training_accuracy_pct"], 2),
                "Val Acc %": round(r["validation_accuracy_pct"], 2),
                "Eligible": "Yes" if r["eligible"] else "No",
                "Status": r["status"],
            }
        )
    df = pd.DataFrame(rows).sort_values("Val F1 %", ascending=False).reset_index(drop=True)
    df.to_csv(COMPARISON_CSV_PATH, index=False)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    md = "\n".join(
        [
            "# NEO Hazard Model Comparison",
            "",
            header,
            sep,
            *body,
            "",
            f"**Champion:** {DISPLAY_NAMES[champion]}",
            "",
        ]
    )
    COMPARISON_MD_PATH.write_text(md, encoding="utf-8")
    return df


def main() -> None:
    """Tune all candidate models, log to MLflow, select champion, and write reports."""
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    sel_cfg = config["selection"]
    meas_cfg = config["measurement"]
    gap_limit = float(sel_cfg["max_score_gap_pct"])
    use_penalty = bool(sel_cfg.get("gap_penalty_in_search", True))
    penalty_weight = float(sel_cfg.get("gap_penalty_weight", 1.0))

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])
    opt_sample = int(config.get("opt_sample", 0))
    use_smote = bool(config.get("use_smote", True))
    smote_k = int(config.get("smote_k_neighbors", 3))

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET].astype(int)

    if opt_sample > 0 and len(X_train) > opt_sample:
        X_opt, _, y_opt, _ = train_test_split(
            X_train, y_train, train_size=opt_sample, random_state=random_state, stratify=y_train
        )
    else:
        X_opt, y_opt = X_train, y_train

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment(config["experiment_name"])
    results = {}

    for model_name in MODEL_NAMES:
        print(f"\n--- Optimizing {DISPLAY_NAMES[model_name]} ({n_trials} trials on {len(X_opt):,} rows) ---")

        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "n_trials": n_trials,
                    "cv_folds": cv_folds,
                    "opt_sample_rows": len(X_opt),
                    "use_smote": use_smote,
                    "random_state": random_state,
                    "max_score_gap_pct": gap_limit,
                }
            )

            def objective(trial: optuna.Trial) -> float:
                scaler_type, model_params = suggest_params(model_name, trial)
                candidate = build_pipeline(
                    model_name,
                    model_params,
                    scaler_type,
                    random_state,
                    use_smote=use_smote,
                    smote_k=smote_k,
                )
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
                cv_result = cross_validate(
                    candidate,
                    X_opt,
                    y_opt,
                    scoring={"f1": "f1", "accuracy": "accuracy"},
                    cv=cv,
                    n_jobs=1,
                    return_train_score=True,
                )
                val_f1 = float(cv_result["test_f1"].mean())
                train_f1 = float(cv_result["train_f1"].mean())
                val_acc = float(cv_result["test_accuracy"].mean())
                gap_pct = (train_f1 - val_f1) * 100.0

                objective_value = val_f1
                if use_penalty and gap_pct >= gap_limit:
                    objective_value -= penalty_weight * (gap_pct - gap_limit + 1.0) / 100.0

                trial.set_user_attr("cv_validation_f1", val_f1)
                trial.set_user_attr("cv_training_f1", train_f1)
                trial.set_user_attr("cv_validation_accuracy", val_acc)
                trial.set_user_attr("cv_gap_pct", gap_pct)

                with mlflow.start_run(run_name=f"{model_name}_trial_{trial.number}", nested=True):
                    mlflow.log_param("scaler_type", scaler_type)
                    mlflow.log_params(model_params)
                    mlflow.log_metrics(
                        {
                            "cv_f1": val_f1,
                            "cv_train_f1": train_f1,
                            "cv_accuracy": val_acc,
                            "cv_gap_pct": gap_pct,
                            "objective_value": float(objective_value),
                        }
                    )

                return float(objective_value)

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=random_state),
            )
            search_start = time.time()
            study.optimize(objective, n_trials=n_trials)
            search_time = time.time() - search_start

            best_scaler = study.best_params["scaler_type"]
            best_model_params = {k: v for k, v in study.best_params.items() if k != "scaler_type"}
            if model_name == "LogisticRegression":
                best_model_params.update({"solver": "liblinear", "max_iter": 1500})
            elif model_name == "LinearSVM":
                best_model_params.update({"max_iter": 3000})

            best_cv_val_f1 = float(study.best_trial.user_attrs["cv_validation_f1"])
            best_cv_val_acc = float(study.best_trial.user_attrs["cv_validation_accuracy"])

            final_pipeline, train_time = fit_with_timing(
                model_name,
                best_model_params,
                best_scaler,
                X_train,
                y_train,
                int(meas_cfg["training_time_repeats"]),
                random_state,
                use_smote=use_smote,
                smote_k=smote_k,
            )

            model_path = MODELS_DIR / f"{model_name}.pkl"
            joblib.dump(final_pipeline, model_path)
            size_mb = file_size_mb(model_path)

            train_preds = final_pipeline.predict(X_train)
            train_f1_pct = 100.0 * float(f1_score(y_train, train_preds, zero_division=0))
            val_f1_pct = 100.0 * best_cv_val_f1
            f1_gap_pct = train_f1_pct - val_f1_pct

            train_acc_pct = 100.0 * float(accuracy_score(y_train, train_preds))
            val_acc_pct = 100.0 * best_cv_val_acc
            accuracy_gap_pct = train_acc_pct - val_acc_pct

            pred_ms = measure_prediction_ms(
                final_pipeline,
                X_train,
                int(meas_cfg["prediction_n_samples"]),
                int(meas_cfg["prediction_repeats"]),
                random_state,
            )

            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            mlflow.log_metrics(
                {
                    "best_cv_f1": best_cv_val_f1,
                    "best_cv_accuracy": best_cv_val_acc,
                    "training_f1_pct": train_f1_pct,
                    "validation_f1_pct": val_f1_pct,
                    "f1_gap_pct": f1_gap_pct,
                    "training_accuracy_pct": train_acc_pct,
                    "validation_accuracy_pct": val_acc_pct,
                    "accuracy_gap_pct": accuracy_gap_pct,
                    "model_size_mb": size_mb,
                    "training_time_seconds": train_time,
                    "prediction_time_ms": pred_ms,
                    "search_time_seconds": float(search_time),
                }
            )
            mlflow.log_artifact(str(model_path), artifact_path="models")

            results[model_name] = {
                "best_params": study.best_params,
                "model_size_mb": float(size_mb),
                "training_time_seconds": float(train_time),
                "prediction_time_ms": float(pred_ms),
                "training_f1_pct": float(train_f1_pct),
                "validation_f1_pct": float(val_f1_pct),
                "f1_gap_pct": float(f1_gap_pct),
                "training_accuracy_pct": float(train_acc_pct),
                "validation_accuracy_pct": float(val_acc_pct),
                "accuracy_gap_pct": float(accuracy_gap_pct),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace("\\", "/"),
            }

            print(
                f"{model_name}: val_f1={val_f1_pct:.2f}% train_f1={train_f1_pct:.2f}% "
                f"gap={f1_gap_pct:.2f}pp val_acc={val_acc_pct:.2f}% "
                f"size={size_mb:.3f}MB fit={train_time:.3f}s predict={pred_ms:.3f}ms"
            )

    champion, explanation, fallback_used, ranked = select_champion(results, sel_cfg)

    champion_path = MODELS_DIR / "model.pkl"
    shutil.copy2(MODELS_DIR / f"{champion}.pkl", champion_path)

    champ = results[champion]
    selection = dict(results)
    selection["champion"] = {
        "model_name": champion,
        "display_name": DISPLAY_NAMES[champion],
        "best_cv_f1": champ["validation_f1_pct"] / 100.0,
        "best_cv_accuracy": champ["validation_accuracy_pct"] / 100.0,
        "criteria": {
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ["training_time_seconds"],
            "prediction_time_ms": champ["prediction_time_ms"],
            "training_f1_pct": champ["training_f1_pct"],
            "validation_f1_pct": champ["validation_f1_pct"],
            "f1_gap_pct": champ["f1_gap_pct"],
            "training_accuracy_pct": champ["training_accuracy_pct"],
            "validation_accuracy_pct": champ["validation_accuracy_pct"],
            "accuracy_gap_pct": champ["accuracy_gap_pct"],
        },
        "explanation": explanation,
    }
    selection["champion_model_path"] = str(champion_path).replace("\\", "/")
    selection["selection_policy"] = {
        "primary_metric": "f1",
        "max_score_gap_pct (strictly below)": gap_limit,
        "score_tolerance_pct": float(sel_cfg["score_tolerance_pct"]),
        "weights": sel_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "selection_data": "training data only (CV validation); test set untouched",
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)

    comparison = write_comparison_reports(results, champion)

    with mlflow.start_run(run_name="champion_selection"):
        mlflow.log_param("champion_model", champion)
        mlflow.log_param("fallback_used", fallback_used)
        mlflow.log_metrics(
            {
                "champion_validation_f1_pct": champ["validation_f1_pct"],
                "champion_f1_gap_pct": champ["f1_gap_pct"],
                "champion_validation_accuracy_pct": champ["validation_accuracy_pct"],
                "champion_model_size_mb": champ["model_size_mb"],
                "champion_training_time_seconds": champ["training_time_seconds"],
                "champion_prediction_time_ms": champ["prediction_time_ms"],
            }
        )
        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))

    print("\n=== Model comparison ===")
    print(comparison.drop(columns=["Status"]).to_string(index=False))
    print(f"\nChampion: {DISPLAY_NAMES[champion]}")
    print(explanation)
    print(f"Champion model saved to: {champion_path}")
    print(f"Selection details: {SELECTION_PATH}")
    print(f"Comparison report: {COMPARISON_CSV_PATH} / {COMPARISON_MD_PATH}")


if __name__ == "__main__":
    main()
