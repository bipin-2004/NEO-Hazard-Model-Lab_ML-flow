import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="NEO Hazard Model Lab",
    page_icon="☄️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "neo.csv"
MODEL_PATH = BASE_DIR / "models" / "Linear_SVM_pipeline.pkl"
COMPARISON_PATH = BASE_DIR / "neo_model_comparison.csv"

# --------------------------------------------------
# LOAD DATA / MODEL
# --------------------------------------------------
@st.cache_data

def load_data(path):
    return pd.read_csv(path)


@st.cache_resource

def load_model(path):
    with open(path, "rb") as file:
        return pickle.load(file)


@st.cache_data

def load_comparison(path):
    return pd.read_csv(path)



if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}. Put neo.csv in the project root.")
    st.stop()

df = load_data(DATA_PATH)

model = None
if MODEL_PATH.exists():
    model = load_model(MODEL_PATH)

else:
    st.sidebar.warning("Trained Linear SVM pickle not found. Prediction is unavailable.")


comparison = None
if COMPARISON_PATH.exists():
    comparison = load_comparison(COMPARISON_PATH)

# --------------------------------------------------
# SIDEBAR - MODEL INFORMATION
# --------------------------------------------------
with st.sidebar:
    st.header("About the model")
    st.write("**Best Model:** Linear SVM")
    st.write("**Task:** Binary classification")
    st.write("**Dataset:** NASA Near-Earth Objects")
    st.write(f"**Dataset rows:** {len(df):,}")
    st.write("**Test-set results**")
    st.write("- F1: 0.9535")
    st.write("- Accuracy: 0.9914")
    st.write("- Precision: 1.0000")
    st.write("- Recall: 0.9112")
    st.divider()
    st.caption(
        "Screening predictions only. This app is not an official NASA risk assessment."
    )

# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------
st.title("☄️ NEO Hazard Model Lab")
st.write(
    "Explore the dataset, compare trained machine-learning models, and predict "
    "whether a Near-Earth Object is classified as potentially hazardous."
)


tab_predict, tab_dataset, tab_performance = st.tabs(
    ["🔭 Prediction", "📊 Dataset", "🏆 Model Performance"]
)


# --------------------------------------------------
# PREDICTION TAB
# --------------------------------------------------
with tab_predict:
    st.subheader("Asteroid Parameters")
    st.write("Enter the asteroid characteristics, then run the trained Linear SVM pipeline.")


    # Read constant categorical options from the dataset, with safe fallbacks.
    orbit_values = sorted(df["orbiting_body"].dropna().astype(str).unique().tolist()) if "orbiting_body" in df else ["Earth"]
    sentry_values = df["sentry_object"].dropna().unique().tolist() if "sentry_object" in df else [False]
    sentry_values = [bool(x) for x in sentry_values]


    with st.form("neo_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            neo_id = st.number_input("Asteroid ID", min_value=0, value=1, step=1)
            neo_name = st.text_input("Asteroid Name", value="Test Asteroid")
            diameter_min = st.number_input("Estimated Minimum Diameter (km)", min_value=0.0, value=0.05, format="%.6f")
            relative_velocity = st.number_input("Relative Velocity (km/s)", min_value=0.0, value=15.0, format="%.4f")
            miss_distance = st.number_input("Miss Distance (km)", min_value=0.0, value=5_000_000.0, format="%.2f")
        with col2:
            diameter_max = st.number_input("Estimated Maximum Diameter (km)", min_value=0.0, value=0.15, format="%.6f")
            absolute_magnitude = st.number_input("Absolute Magnitude", value=22.0, format="%.4f")
            orbiting_body = st.selectbox("Orbiting Body", orbit_values, index=0)
            sentry_object = st.selectbox("Sentry Object", sentry_values, format_func=lambda x: "Yes" if x else "No")

        predict_button = st.form_submit_button("Predict Hazard", type="primary")

    if predict_button:
        if model is None:
            st.error("Model file is unavailable. Check models/Linear_SVM_pipeline.pkl.")
        elif diameter_max < diameter_min:
            st.error("Maximum diameter must be greater than or equal to minimum diameter.")
        elif not neo_name.strip():
            st.error("Please enter an asteroid name.")
        else:
            # Include name because the loaded pipeline explicitly requires this input column.
            input_data = pd.DataFrame([{
                "id": neo_id,
                "name": neo_name.strip(),
                "est_diameter_min": diameter_min,
                "est_diameter_max": diameter_max,
                "relative_velocity": relative_velocity,
                "miss_distance": miss_distance,
                "orbiting_body": orbiting_body,
                "sentry_object": sentry_object,
                "absolute_magnitude": absolute_magnitude,
            }])
            try:
                prediction = model.predict(input_data)[0]
                st.session_state["neo_prediction"] = bool(prediction)
                st.session_state["neo_input"] = input_data
                st.session_state["neo_name"] = neo_name.strip()
            except Exception as error:
                st.session_state.pop("neo_prediction", None)
                st.error(f"Prediction failed: {error}")

    if "neo_prediction" in st.session_state:
        st.divider()
        st.subheader("Prediction Result")
        if st.session_state["neo_prediction"]:
            st.warning("⚠️ Predicted classification: POTENTIALLY HAZARDOUS")
        else:
            st.success("✅ Predicted classification: NON-HAZARDOUS")
        st.write(f"**Asteroid:** {st.session_state.get('neo_name', 'User input')}")
        st.caption("This is the model's classification, not a confirmed astronomical hazard determination.")
        with st.expander("View submitted input"):
            st.dataframe(st.session_state["neo_input"], use_container_width=True, hide_index=True)

# --------------------------------------------------
# DATASET TAB
# --------------------------------------------------
with tab_dataset:
    st.subheader("Dataset Overview")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Total Objects", f"{len(df):,}")
    metric_cols[1].metric("Columns", df.shape[1])
    if "hazardous" in df.columns:
        metric_cols[2].metric("Hazardous Objects", f"{int(df['hazardous'].sum()):,}")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(25), use_container_width=True)

    if "hazardous" in df.columns:
        st.subheader("Hazardous vs Non-Hazardous Objects")
        counts = df["hazardous"].value_counts()
        chart_df = pd.DataFrame({
            "Classification": ["Non-Hazardous", "Hazardous"],
            "Count": [int((df["hazardous"] == False).sum()), int((df["hazardous"] == True).sum())],
        })
        st.bar_chart(chart_df.set_index("Classification"))

# --------------------------------------------------
# MODEL PERFORMANCE / MODEL COMPARISON TAB
# --------------------------------------------------
with tab_performance:
    st.subheader("Model Performance Comparison")
    st.write("Compare the six trained models across the evaluation metrics recorded in the model comparison CSV.")


    if comparison is None:
        st.warning("neo_model_comparison.csv was not found. Place it in the project root to enable model comparison.")
    else:
        # Model names are expected to be stored in the Model column.
        if "Model" not in comparison.columns:
            st.error("The comparison file needs a 'Model' column.")
        else:
            # Normalize metric names for sorting/display while retaining original CSV columns.
            numeric_metrics = [c for c in comparison.columns if c != "Model" and pd.api.types.is_numeric_dtype(comparison[c])]
            preferred = [c for c in ["test_f1", "test_accuracy", "test_precision", "test_recall", "test_roc_auc", "CV_F1"] if c in numeric_metrics]
            metrics = preferred + [c for c in numeric_metrics if c not in preferred]

            if "test_f1" in comparison.columns:
                best_row = comparison.loc[comparison["test_f1"].idxmax()]
                best_model_name = str(best_row["Model"])
                st.success(f"Best model by Test F1: **{best_model_name}** — {best_row['test_f1']:.4f}")

                k1, k2, k3, k4 = st.columns(4)
                if "test_accuracy" in comparison.columns:
                    k1.metric("Best Model Test Accuracy", f"{best_row['test_accuracy']:.2%}")
                k2.metric("Best Model Test F1", f"{best_row['test_f1']:.2%}")
                if "test_precision" in comparison.columns:
                    k3.metric("Best Model Precision", f"{best_row['test_precision']:.2%}")
                if "test_recall" in comparison.columns:
                    k4.metric("Best Model Recall", f"{best_row['test_recall']:.2%}")

            st.markdown("#### Full Model Metrics")
            st.dataframe(comparison, use_container_width=True, hide_index=True)


            if metrics:
                selected_metric = st.selectbox("Choose metric to compare", metrics, index=metrics.index("test_f1") if "test_f1" in metrics else 0)
                st.markdown(f"#### {selected_metric} by Model")
                chart_df = comparison[["Model", selected_metric]].dropna().set_index("Model").sort_values(selected_metric, ascending=False)
                st.bar_chart(chart_df)
                st.markdown("#### Compare two metrics")
                metric_options = metrics
                metric1 = st.selectbox("First metric", metric_options, index=metric_options.index("test_f1") if "test_f1" in metric_options else 0, key="metric_one")
                metric2_default = metric_options.index("test_accuracy") if "test_accuracy" in metric_options else (1 if len(metric_options) > 1 else 0)
                metric2 = st.selectbox("Second metric", metric_options, index=metric2_default, key="metric_two")
                if metric1 != metric2:
                    two_metric_df = comparison.set_index("Model")[[metric1, metric2]]
                    st.line_chart(two_metric_df)

            st.markdown("#### Best Model Details")
            if "test_f1" in comparison.columns:
                st.write(f"**Selected model:** {best_model_name}")
                st.write("Selection is based on the highest recorded Test F1 score in this comparison table.")
