"""Streamlit web app for NEO Hazard prediction, model comparison, and data drift monitoring."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    from scipy.stats import ks_2samp
except ImportError:  # pragma: no cover - fallback if scipy is absent
    ks_2samp = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "neo.csv"
INGESTED_DATA_PATH = BASE_DIR / "data" / "ingested" / "neo.csv"
INCOMING_DATA_PATH = BASE_DIR / "data" / "incoming" / "new_neo_data.csv"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
DETAILS_PATH = BASE_DIR / "reports" / "evaluation_details.json"

# Must match FEATURE_COLUMNS in src/feature_engineering.py
FEATURES = [
    "est_diameter_min",
    "est_diameter_max",
    "relative_velocity",
    "miss_distance",
    "absolute_magnitude",
]

st.set_page_config(page_title="NEO Hazard Model Lab", page_icon="☄️", layout="wide")


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path) if path.exists() else None


@st.cache_data
def load_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _ks_test(ref_vals: np.ndarray, cur_vals: np.ndarray) -> tuple[float, float]:
    """Return two-sample KS statistic and p-value."""
    if ks_2samp is not None:
        res = ks_2samp(ref_vals, cur_vals)
        return float(res.statistic), float(res.pvalue)

    data_all = np.sort(np.concatenate([ref_vals, cur_vals]))
    cdf_ref = np.searchsorted(np.sort(ref_vals), data_all, side="right") / len(ref_vals)
    cdf_cur = np.searchsorted(np.sort(cur_vals), data_all, side="right") / len(cur_vals)
    stat = float(np.max(np.abs(cdf_ref - cdf_cur)))
    n_eff = (len(ref_vals) * len(cur_vals)) / (len(ref_vals) + len(cur_vals))
    lam = (np.sqrt(n_eff) + 0.12 + 0.11 / np.sqrt(n_eff)) * stat
    pval = float(min(1.0, max(0.0, 2.0 * np.exp(-2.0 * lam * lam))))
    return stat, pval


def _compute_psi(ref_vals: np.ndarray, cur_vals: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using reference quantile bin edges."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref_vals, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(1, ref_counts.sum()), eps, None)
    cur_pct = np.clip(cur_counts / max(1, cur_counts.sum()), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_drift_report(ref_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-feature shift, KS test, and PSI between reference and new data."""
    rows = []
    for col in FEATURES:
        ref_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(new_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ref_mean = float(np.mean(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        ref_std = float(np.std(ref_vals))
        cur_std = float(np.std(cur_vals))
        mean_shift_pct = ((cur_mean - ref_mean) / abs(ref_mean) * 100.0) if abs(ref_mean) > 1e-12 else 0.0

        ks_stat, ks_pval = _ks_test(ref_vals, cur_vals)
        psi = _compute_psi(ref_vals, cur_vals)

        if len(cur_vals) < 10:
            status = "Too Few Rows (<10)"
        elif ks_pval < 0.05 or psi >= 0.25:
            status = "Drift Detected"
        elif psi >= 0.10:
            status = "Moderate Shift"
        else:
            status = "Stable"

        rows.append(
            {
                "Feature": col,
                "Ref Mean": round(ref_mean, 4),
                "New Mean": round(cur_mean, 4),
                "Mean Shift %": round(mean_shift_pct, 2),
                "Ref Std": round(ref_std, 4),
                "New Std": round(cur_std, 4),
                "KS Stat": round(ks_stat, 4),
                "KS p-value": round(ks_pval, 6),
                "PSI": round(psi, 4),
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


def _build_distribution_df(ref_vals: np.ndarray, cur_vals: np.ndarray, bins: int = 20) -> pd.DataFrame:
    """Create binned density comparison DataFrame for charting reference vs new data."""
    lo = float(min(np.percentile(ref_vals, 1), np.min(cur_vals)))
    hi = float(max(np.percentile(ref_vals, 99), np.max(cur_vals)))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    ref_hist, _ = np.histogram(np.clip(ref_vals, lo, hi), bins=edges)
    cur_hist, _ = np.histogram(np.clip(cur_vals, lo, hi), bins=edges)
    labels = [f"{edges[i]:.3g}" for i in range(bins)]
    return pd.DataFrame(
        {
            "Bin Start": labels,
            "Reference (%)": np.round(ref_hist / max(1, ref_hist.sum()) * 100.0, 2),
            "New Data (%)": np.round(cur_hist / max(1, cur_hist.sum()) * 100.0, 2),
        }
    ).set_index("Bin Start")


model = load_model(MODEL_PATH)
data_path = RAW_DATA_PATH if RAW_DATA_PATH.exists() else INGESTED_DATA_PATH
df = load_csv(data_path)
comparison = load_csv(COMPARISON_PATH)
metrics = load_json(METRICS_PATH)
details = load_json(DETAILS_PATH)

with st.sidebar:
    st.header("About the Champion Model")
    if details and metrics:
        st.write(f"**Champion Model:** {details.get('champion_display_name', details.get('champion_model'))}")
        st.write("**Task:** Binary classification")
        st.write("**Dataset:** NASA Near-Earth Objects")
        st.write("**Test-set results**")
        st.write(f"- F1: {metrics['f1']:.4f}")
        st.write(f"- Accuracy: {metrics['accuracy']:.4f}")
        st.write(f"- Precision: {metrics['precision']:.4f}")
        st.write(f"- Recall: {metrics['recall']:.4f}")
        st.write(f"- ROC-AUC: {metrics['roc_auc']:.4f}")
    else:
        st.write("**Task:** Binary classification (Hazardous vs Non-Hazardous)")
        st.info("Run `dvc repro` to populate champion metrics and comparison reports.")
    st.divider()
    st.caption("Screening predictions only. Not an official NASA risk assessment.")

st.title("☄️ NEO Hazard Model Lab")
st.write(
    "Predict whether a Near-Earth Object is potentially hazardous, inspect "
    "DVC pipeline metrics across all six candidate models, and monitor data drift on new data."
)

if model is None:
    st.error(
        f"Champion model not found at `{MODEL_PATH}`. "
        "Run `dvc repro` (or `dvc pull`) to generate `models/model.pkl`."
    )
    st.stop()

tab_predict, tab_dataset, tab_performance, tab_drift = st.tabs(
    ["🔭 Prediction", "📊 Dataset", "🏆 Model Performance", "📉 Data Drift & New Data"]
)

with tab_predict:
    st.subheader("Asteroid Parameters")
    with st.form("neo_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            asteroid_name = st.text_input("Asteroid Name (display only)", value="Test Asteroid")
            diameter_min = st.number_input("Estimated Minimum Diameter (km)", min_value=0.0, value=0.05, format="%.6f")
            relative_velocity = st.number_input("Relative Velocity (km/h)", min_value=0.0, value=50000.0, format="%.2f")
        with col2:
            diameter_max = st.number_input("Estimated Maximum Diameter (km)", min_value=0.0, value=0.15, format="%.6f")
            miss_distance = st.number_input("Miss Distance (km)", min_value=0.0, value=5_000_000.0, format="%.2f")
            absolute_magnitude = st.number_input("Absolute Magnitude", value=22.0, format="%.4f")

        submitted = st.form_submit_button("Predict Hazard", type="primary")

    if submitted:
        if diameter_max < diameter_min:
            st.error("Maximum diameter must be greater than or equal to minimum diameter.")
        else:
            input_data = pd.DataFrame(
                [[diameter_min, diameter_max, relative_velocity, miss_distance, absolute_magnitude]],
                columns=FEATURES,
            )
            prediction = int(model.predict(input_data)[0])
            st.divider()
            st.subheader("Prediction Result")
            if prediction == 1:
                st.warning(f"⚠️ **{asteroid_name}** — Predicted classification: **POTENTIALLY HAZARDOUS**")
            else:
                st.success(f"✅ **{asteroid_name}** — Predicted classification: **NON-HAZARDOUS**")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_data)[0]
                proba_df = pd.DataFrame(
                    {"Probability": proba},
                    index=["Non-Hazardous (0)", "Hazardous (1)"],
                )
                st.bar_chart(proba_df)

            with st.expander("View submitted feature vector"):
                st.dataframe(input_data, use_container_width=True, hide_index=True)

with tab_dataset:
    if df is None:
        st.info("Dataset (`data/raw/neo.csv`) is not bundled in this runtime environment.")
    else:
        st.subheader("Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Objects", f"{len(df):,}")
        c2.metric("Columns", df.shape[1])
        if "hazardous" in df.columns:
            c3.metric("Hazardous Objects", f"{int(df['hazardous'].astype(bool).sum()):,}")
        st.dataframe(df.head(25), use_container_width=True)

        if "hazardous" in df.columns:
            st.subheader("Hazardous vs Non-Hazardous Distribution")
            haz_series = df["hazardous"].astype(bool)
            dist_df = pd.DataFrame(
                {
                    "Classification": ["Non-Hazardous", "Hazardous"],
                    "Count": [int((~haz_series).sum()), int(haz_series.sum())],
                }
            ).set_index("Classification")
            st.bar_chart(dist_df)

with tab_performance:
    if comparison is None:
        st.info("Run `dvc repro` to generate `reports/model_comparison.csv`.")
    else:
        st.subheader("Model Comparison (Training/CV & Multi-Criteria Selection)")
        if details:
            st.success(details.get("selection_explanation", ""))
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        if "Val F1 %" in comparison.columns:
            st.markdown("#### Validation F1 (%) by Model")
            st.bar_chart(comparison.set_index("Model")["Val F1 %"])

    if details and "all_models_test_metrics" in details:
        st.markdown("#### Untouched Test Set Metrics (All Models)")
        test_df = pd.DataFrame.from_dict(details["all_models_test_metrics"], orient="index")
        test_df.index.name = "Model"
        st.dataframe(test_df.reset_index(), use_container_width=True, hide_index=True)

with tab_drift:
    st.subheader("Data Drift Monitoring & New Data Intake")
    st.write(
        "Upload a CSV batch or add new asteroid observations manually below to score them "
        "and check for feature/prediction drift against the reference dataset."
    )

    if "drift_new_data" not in st.session_state:
        if INCOMING_DATA_PATH.exists():
            st.session_state["drift_new_data"] = pd.read_csv(INCOMING_DATA_PATH)
        else:
            st.session_state["drift_new_data"] = pd.DataFrame(columns=FEATURES)

    col_upload, col_manual = st.columns(2)

    with col_upload:
        st.markdown("#### 1. Upload New CSV Batch")
        sample_template = pd.DataFrame(
            [[0.05, 0.15, 50000.0, 5_000_000.0, 22.0]],
            columns=FEATURES,
        ).to_csv(index=False)
        st.download_button(
            "Download CSV template",
            data=sample_template,
            file_name="neo_new_data_template.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV with NEO feature columns", type=["csv"])
        if uploaded is not None:
            try:
                uploaded_df = pd.read_csv(uploaded)
                missing_cols = sorted(set(FEATURES) - set(uploaded_df.columns))
                if missing_cols:
                    st.error(f"Uploaded CSV is missing required feature columns: {missing_cols}")
                else:
                    clean_upload = uploaded_df[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()
                    if st.button("Load / Append Uploaded CSV", type="primary"):
                        st.session_state["drift_new_data"] = pd.concat(
                            [st.session_state["drift_new_data"], clean_upload],
                            ignore_index=True,
                        )
                        st.success(f"Added {len(clean_upload):,} rows from uploaded CSV.")
            except Exception as err:
                st.error(f"Failed to read uploaded CSV: {err}")

        if df is not None:
            st.markdown("**Quick Demo Batches**")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Sample 200 Reference Rows"):
                    st.session_state["drift_new_data"] = df[FEATURES].sample(
                        n=min(200, len(df)), random_state=42
                    ).reset_index(drop=True)
            with b2:
                if st.button("Simulate 200 Drifted Rows"):
                    sim = df[FEATURES].sample(n=min(200, len(df)), random_state=99).reset_index(drop=True)
                    sim["est_diameter_min"] = sim["est_diameter_min"] * 2.5
                    sim["est_diameter_max"] = sim["est_diameter_max"] * 2.5
                    sim["relative_velocity"] = sim["relative_velocity"] * 1.45
                    sim["absolute_magnitude"] = sim["absolute_magnitude"] - 2.0
                    st.session_state["drift_new_data"] = sim

    with col_manual:
        st.markdown("#### 2. Add a Single New Observation")
        with st.form("add_new_data_form"):
            m1, m2 = st.columns(2)
            with m1:
                new_dmin = st.number_input("est_diameter_min (km)", min_value=0.0, value=0.12, format="%.6f", key="d_min")
                new_vel = st.number_input("relative_velocity (km/h)", min_value=0.0, value=65000.0, format="%.2f", key="d_vel")
                new_mag = st.number_input("absolute_magnitude", value=20.5, format="%.4f", key="d_mag")
            with m2:
                new_dmax = st.number_input("est_diameter_max (km)", min_value=0.0, value=0.28, format="%.6f", key="d_max")
                new_dist = st.number_input("miss_distance (km)", min_value=0.0, value=12_000_000.0, format="%.2f", key="d_dist")
            add_row_btn = st.form_submit_button("Add Row to New Data")

        if add_row_btn:
            if new_dmax < new_dmin:
                st.error("est_diameter_max must be >= est_diameter_min.")
            else:
                new_row = pd.DataFrame(
                    [[new_dmin, new_dmax, new_vel, new_dist, new_mag]],
                    columns=FEATURES,
                )
                st.session_state["drift_new_data"] = pd.concat(
                    [st.session_state["drift_new_data"], new_row],
                    ignore_index=True,
                )
                st.success("Added 1 new observation.")

    st.divider()
    new_data_df = st.session_state["drift_new_data"]

    st.markdown(f"#### Current New Data Batch ({len(new_data_df):,} rows)")
    act1, act2, act3 = st.columns(3)
    with act1:
        if not new_data_df.empty:
            st.download_button(
                "Download New Data CSV",
                data=new_data_df.to_csv(index=False),
                file_name="new_neo_data.csv",
                mime="text/csv",
            )
    with act2:
        if not new_data_df.empty and st.button("Save to data/incoming/new_neo_data.csv"):
            INCOMING_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            new_data_df.to_csv(INCOMING_DATA_PATH, index=False)
            st.success(f"Saved {len(new_data_df):,} rows to `{INCOMING_DATA_PATH.relative_to(BASE_DIR)}`.")
    with act3:
        if not new_data_df.empty and st.button("Clear New Data"):
            st.session_state["drift_new_data"] = pd.DataFrame(columns=FEATURES)
            st.rerun()

    if new_data_df.empty:
        st.info("Add at least one row or upload a CSV batch above to run predictions and drift checks.")
    else:
        edited_df = st.data_editor(new_data_df, num_rows="dynamic", use_container_width=True)
        st.session_state["drift_new_data"] = edited_df
        scored_df = edited_df[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()

        if scored_df.empty:
            st.warning("No valid numeric rows available for scoring and drift analysis.")
        else:
            preds = model.predict(scored_df).astype(int)
            scored_with_preds = scored_df.copy()
            scored_with_preds["predicted_hazardous"] = preds
            if hasattr(model, "predict_proba"):
                scored_with_preds["hazard_probability"] = np.round(model.predict_proba(scored_df)[:, 1], 4)

            new_haz_rate = float(np.mean(preds) * 100.0)
            ref_haz_rate = (
                float(df["hazardous"].astype(bool).mean() * 100.0)
                if df is not None and "hazardous" in df.columns
                else None
            )

            st.markdown("#### Batch Predictions & Prediction Drift")
            p1, p2, p3 = st.columns(3)
            p1.metric("Rows Scored", f"{len(scored_df):,}")
            p2.metric("Predicted Hazardous", f"{int(preds.sum()):,} ({new_haz_rate:.2f}%)")
            if ref_haz_rate is not None:
                p3.metric(
                    "Reference Hazardous Rate",
                    f"{ref_haz_rate:.2f}%",
                    delta=f"{new_haz_rate - ref_haz_rate:+.2f} pp",
                )

            with st.expander("View scored new data rows"):
                st.dataframe(scored_with_preds, use_container_width=True, hide_index=True)

            if df is None:
                st.warning("Reference dataset is unavailable; cannot compute feature drift.")
            else:
                st.markdown("#### Feature Drift Report (Reference vs New Data)")
                if len(scored_df) < 10:
                    st.info("Add at least 10 rows for reliable KS-test and PSI drift detection.")

                drift_report = compute_drift_report(df, scored_df)
                drifted_count = int((drift_report["Status"] == "Drift Detected").sum())
                moderate_count = int((drift_report["Status"] == "Moderate Shift").sum())

                if len(scored_df) >= 10:
                    if drifted_count > 0:
                        st.error(
                            f"⚠️ Data drift detected in **{drifted_count} of {len(FEATURES)}** features "
                            "(KS p-value < 0.05 or PSI ≥ 0.25)."
                        )
                    elif moderate_count > 0:
                        st.warning(f"Moderate distribution shift observed in {moderate_count} feature(s).")
                    else:
                        st.success("✅ No significant feature drift detected across all 5 features.")

                st.dataframe(drift_report, use_container_width=True, hide_index=True)

                chosen_feature = st.selectbox("Inspect feature distribution", FEATURES)
                ref_vals = pd.to_numeric(df[chosen_feature], errors="coerce").dropna().to_numpy()
                cur_vals = pd.to_numeric(scored_df[chosen_feature], errors="coerce").dropna().to_numpy()
                chart_df = _build_distribution_df(ref_vals, cur_vals)
                st.markdown(f"##### {chosen_feature}: Reference vs New Data (%)")
                st.bar_chart(chart_df)
