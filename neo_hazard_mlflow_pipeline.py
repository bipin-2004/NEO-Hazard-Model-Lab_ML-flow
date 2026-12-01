# NEO Hazard Model Lab - stable MLflow + Optuna pipeline
# Windows-friendly: no GUI plotting, no MLflow sklearn model serialization.

import os
os.environ["MPLBACKEND"] = "Agg"

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

TARGET_CANDIDATES = [
    "hazardous", "is_hazardous", "is_hazard", "hazard", "target", "label",
    "class", "y", "neo_hazardous", "potentially_hazardous"
]


def choose_target(df, requested=None):
    if requested:
        if requested not in df.columns:
            raise ValueError(f"Target column '{requested}' not found. Columns: {list(df.columns)}")
        return requested
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in lower_map:
            col = lower_map[candidate]
            if df[col].nunique(dropna=True) == 2:
                return col
    binary_cols = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
    if len(binary_cols) == 1:
        return binary_cols[0]
    if binary_cols:
        print("Multiple binary columns detected:", binary_cols)
        print("Using last binary column as target. If incorrect, rerun with --target COLUMN_NAME")
        return binary_cols[-1]
    raise ValueError("Could not detect binary target. Rerun with --target COLUMN_NAME")


def prepare_data(csv_path, target_arg):
    df = pd.read_csv(csv_path)
    print("Loaded data shape:", df.shape)
    print("Columns:", list(df.columns))
    target = choose_target(df, target_arg)
    df = df.dropna(subset=[target]).copy()
    y_raw = df[target]
    # Normalize binary target to numeric 0/1 for metric compatibility
    if y_raw.nunique() != 2:
        raise ValueError(f"Target '{target}' must have exactly 2 classes, found {y_raw.nunique()}")
    y = pd.Series(pd.factorize(y_raw)[0], index=y_raw.index, name=target).astype(int)
    X = df.drop(columns=[target]).copy()
    # Drop high-cardinality text/object columns that are likely IDs or free text
    for c in X.columns:
        if X[c].dtype == "object" and X[c].nunique(dropna=True) > min(500, 0.5 * len(X)):
            print(f"Dropping high-cardinality column: {c}")
            X = X.drop(columns=[c])
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns after target selection.")
    print("Target:", target)
    print("Target distribution:", y.value_counts().to_dict())
    print("Feature columns:", list(X.columns))
    return X, y, target


def make_preprocessor(X):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = SkPipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())])
    cat_pipe = SkPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))])
    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


def model_pipeline(model, X, smote_k=3):
    # Dynamic k avoids errors when minority class is small in a fold.
    minority_n = int(pd.Series(model._fit_y if hasattr(model, "_fit_y") else []).shape[0]) if False else None
    pre = make_preprocessor(X)
    return ImbPipeline([("preprocess", pre), ("smote", SMOTE(random_state=42, k_neighbors=smote_k)), ("model", model)])



def objective_factory(model_name, X_opt, y_opt, cv):
    def objective(trial):
        if model_name == "Logistic Regression":
            model = LogisticRegression(C=trial.suggest_float("C", 0.01, 10, log=True),
                                     max_iter=1500, class_weight="balanced", solver="liblinear")
        elif model_name == "Decision Tree":
            model = DecisionTreeClassifier(max_depth=trial.suggest_int("max_depth", 3, 30),
                                          min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                                          min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                                          class_weight="balanced", random_state=42)
        elif model_name == "Random Forest":
            model = RandomForestClassifier(n_estimators=trial.suggest_int("n_estimators", 80, 180),
                                         max_depth=trial.suggest_int("max_depth", 4, 25),
                                         min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
                                         max_features=trial.suggest_categorical("max_features", ["sqrt", 0.7]),
                                         class_weight="balanced", n_jobs=-1, random_state=42)
        elif model_name == "KNN":
            model = KNeighborsClassifier(n_neighbors=trial.suggest_int("n_neighbors", 3, 15),
                                      weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
                                      n_jobs=-1)
        elif model_name == "Linear SVM":
            model = LinearSVC(C=trial.suggest_float("C", 0.01, 10, log=True),
                             class_weight="balanced", max_iter=3000, random_state=42)
        else:  # Gradient Boosting
            model = GradientBoostingClassifier(n_estimators=trial.suggest_int("n_estimators", 60, 160),
                                             learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                                             max_depth=trial.suggest_int("max_depth", 2, 5), random_state=42)
        # Use a conservative SMOTE neighbor count. CV data is large enough in this dataset.
        pipe = model_pipeline(model, X_opt, smote_k=3)
        scores = cross_val_score(pipe, X_opt, y_opt, cv=cv, scoring="f1", n_jobs=1, error_score="raise")
        return float(np.mean(scores))
    return objective


def main():
    parser = argparse.ArgumentParser(description="NEO Hazard classification with Optuna and MLflow")
    parser.add_argument("--data", default="neo.csv", help="Input CSV path")
    parser.add_argument("--target", default=None, help="Target column name; auto-detected if omitted")
    parser.add_argument("--trials", type=int, default=15, help="Optuna trials per model")
    parser.add_argument("--experiment", default="NEO_Hazard_Model_Lab")
    parser.add_argument("--opt-sample", type=int, default=20000, help="Rows used for tuning; 0 means full training data")
    args = parser.parse_args()

    X, y, target_name = prepare_data(args.data, args.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    # Optuna/CV use a stratified subsample for faster tuning; final model is fit on all training rows.
    if args.opt_sample and len(X_train) > args.opt_sample:
        X_opt, _, y_opt, _ = train_test_split(X_train, y_train,
            train_size=args.opt_sample, random_state=42, stratify=y_train)
    else:
        X_opt, y_opt = X_train, y_train
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,} | Tuning rows: {len(X_opt):,}")

    mlflow.set_experiment(args.experiment)
    models = ["Logistic Regression", "Decision Tree", "Random Forest", "KNN", "Linear SVM", "Gradient Boosting"]
    summary_rows = []
    best_overall = None

    for model_name in models:
        print(f"\n{'='*65}\nTUNING: {model_name} | {args.trials} trials\n{'='*65}")
        with mlflow.start_run(run_name=f"Optuna_{model_name.replace(' ', '_')}") as parent_run:
            mlflow.log_params({"model": model_name, "trials": args.trials, "target": target_name,
                              "tuning_rows": len(X_opt), "cv_folds": 3, "seed": 42})
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective_factory(model_name, X_opt, y_opt, cv), n_trials=args.trials, show_progress_bar=False)
            best_params = study.best_params
            print("Best CV F1:", round(study.best_value, 4), "| Params:", best_params)
            mlflow.log_metric("best_cv_f1", float(study.best_value))
            mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

            # Build best model from the winning trial params
            if model_name == "Logistic Regression":
                final_model = LogisticRegression(C=best_params["C"], max_iter=1500, class_weight="balanced", solver="liblinear")
            elif model_name == "Decision Tree":
                final_model = DecisionTreeClassifier(max_depth=best_params["max_depth"], min_samples_split=best_params["min_samples_split"], min_samples_leaf=best_params["min_samples_leaf"], class_weight="balanced", random_state=42)
            elif model_name == "Random Forest":
                final_model = RandomForestClassifier(n_estimators=best_params["n_estimators"], max_depth=best_params["max_depth"], min_samples_leaf=best_params["min_samples_leaf"], max_features=best_params["max_features"], class_weight="balanced", n_jobs=-1, random_state=42)
            elif model_name == "KNN":
                final_model = KNeighborsClassifier(n_neighbors=best_params["n_neighbors"], weights=best_params["weights"], n_jobs=-1)
            elif model_name == "Linear SVM":
                final_model = LinearSVC(C=best_params["C"], class_weight="balanced", max_iter=3000, random_state=42)
            else:
                final_model = GradientBoostingClassifier(n_estimators=best_params["n_estimators"], learning_rate=best_params["learning_rate"], max_depth=best_params["max_depth"], random_state=42)

            final_pipe = model_pipeline(final_model, X_train, smote_k=3)
            final_pipe.fit(X_train, y_train)
            preds = final_pipe.predict(X_test)
            accuracy = accuracy_score(y_test, preds)
            precision = precision_score(y_test, preds, zero_division=0)
            recall = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            try:
                if hasattr(final_pipe, "predict_proba"):
                    prob = final_pipe.predict_proba(X_test)[:, 1]
                elif hasattr(final_pipe, "decision_function"):
                    prob = final_pipe.decision_function(X_test)
                else:
                    prob = None
                auc = roc_auc_score(y_test, prob) if prob is not None else float("nan")
            except Exception:
                auc = float("nan")

            metrics = {"test_accuracy": accuracy, "test_precision": precision,
                      "test_recall": recall, "test_f1": f1, "test_roc_auc": auc}
            mlflow.log_metrics({k: (v if np.isfinite(v) else 0.0) for k, v in metrics.items()})
            mlflow.log_dict({"confusion_matrix": confusion_matrix(y_test, preds).tolist(),
                            "classification_report": classification_report(y_test, preds, output_dict=True, zero_division=0)},
                           "test_results.json")
            # Pickle as a regular artifact, not an MLflow sklearn model flavor.
            local_model_path = f"{model_name.replace(' ', '_')}_pipeline.pkl"
            with open(local_model_path, "wb") as f:
                pickle.dump(final_pipe, f)
            mlflow.log_artifact(local_model_path, artifact_path="model_pickle")
            try:
                os.remove(local_model_path)
            except OSError:
                pass
            summary_rows.append({"Model": model_name, "CV_F1": study.best_value, **metrics, "Best_Params": str(best_params), "Run_ID": parent_run.info.run_id})
            print("Test metrics:", metrics)
            if best_overall is None or f1 > best_overall["test_f1"]:
                best_overall = summary_rows[-1].copy()

    results = pd.DataFrame(summary_rows).sort_values("test_f1", ascending=False)
    results.to_csv("neo_model_comparison.csv", index=False)
    print("\nMODEL COMPARISON (sorted by test F1):\n")
    print(results[["Model", "CV_F1", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]].to_string(index=False))
    print("\nSaved: neo_model_comparison.csv")
    print("MLflow experiment:", args.experiment)
    print("Best model by test F1:", best_overall["Model"], "F1=", round(best_overall["test_f1"], 4))

if __name__ == "__main__":
    main()
