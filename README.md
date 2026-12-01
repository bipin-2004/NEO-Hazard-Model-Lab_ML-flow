# ☄️ NEO Hazard Model Lab — Asteroid Hazard Prediction & ML Model Benchmarking

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![MLflow](https://img.shields.io/badge/Experiment%20Tracking-MLflow-blue)
![Streamlit](https://img.shields.io/badge/Web%20App-Streamlit-red)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-yellow)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit%20Cloud-brightgreen)

An end-to-end Machine Learning project for predicting whether a Near-Earth Object (NEO) is potentially hazardous based on its physical and orbital characteristics.

The project benchmarks multiple classification algorithms, tracks experiments using MLflow, applies preprocessing and class-imbalance handling, and implements a model-selection strategy that considers validation performance and computational cost. The selected model is deployed through an interactive Streamlit web application.

---

## 🚀 Project Highlights

- End-to-end machine learning workflow
- Benchmarking multiple classification algorithms
- MLflow experiment tracking
- Class imbalance handling using SMOTE
- Validation-based model selection
- F1-gap-based finalist filtering
- Cost-aware model selection
- Interactive Streamlit dashboard
- Cloud deployment

### 🏆 Final Model Selection

**Gradient Boosting** was selected as the final model for deployment.

Rather than choosing a model solely based on the highest validation F1-score, the project uses a selection strategy that considers performance differences and computational cost.

- **F1-gap rule:** Models are filtered using an F1-gap threshold of less than 5.0%.
- **Finalist selection:** Two models qualified within 1.0 percentage point of the best validation F1.
- **Best validation F1:** 48.84%.
- **Cost-based selection:** Gradient Boosting was selected from the finalists because it achieved the lowest weighted cost across model size, training time, and prediction time.

This approach helps balance predictive performance with practical considerations instead of automatically selecting the most computationally expensive or highest-scoring model.

---

## 🏗️ Machine Learning Workflow

The project follows a structured ML workflow:

1. Dataset loading and inspection
2. Data cleaning and preprocessing
3. Numerical feature imputation and scaling
4. Categorical feature encoding
5. Class imbalance handling using SMOTE
6. Training multiple classification algorithms
7. Cross-validation and validation evaluation
8. Model performance and cost comparison
9. MLflow experiment tracking
10. Model selection using performance-gap and cost criteria
11. Serialization of the selected pipeline
12. Deployment through Streamlit

---

## 🏆 Model Benchmarking & Selection

Multiple machine learning algorithms are trained and evaluated to identify a suitable model for NEO hazard classification.

### Model Selection Strategy

The selection process consists of multiple stages:

**Stage 1 — Performance evaluation**

Models are trained and evaluated using relevant classification metrics, with particular focus on F1-score because of the imbalanced target distribution.

**Stage 2 — F1-gap filtering**

Models that satisfy the configured F1-gap rule of less than 5.0% are considered eligible for further comparison.

**Stage 3 — Finalist identification**

Models within 1.0 percentage point of the best validation F1 are considered finalists. In the current experiment, two models qualified, with the best validation F1 reaching 48.84%.

**Stage 4 — Cost-based selection**

The finalists are compared using a weighted cost that considers:

- Model size
- Training time
- Prediction time

Gradient Boosting achieved the lowest weighted cost among the qualifying finalists and was selected as the final model.

### Why Gradient Boosting?

The final model was not selected based on a single metric alone. The selection strategy considers both model performance and practical efficiency.

This makes the benchmarking process more meaningful by evaluating the trade-off between predictive performance and the resources required to train, store, and use the model.

---

## 🧠 Features & Data Processing

The model uses physical and orbital characteristics of Near-Earth Objects.

### Features used for prediction

| Feature | Description |
|---|---|
| `id` | Near-Earth Object identifier |
| `name` | Asteroid/NEO designation |
| `est_diameter_min` | Estimated minimum diameter |
| `est_diameter_max` | Estimated maximum diameter |
| `relative_velocity` | Relative velocity of the object |
| `miss_distance` | Distance of closest approach |
| `orbiting_body` | Orbiting-body classification |
| `sentry_object` | Sentry monitoring indicator |
| `absolute_magnitude` | Absolute magnitude of the object |

### Preprocessing Pipeline

The machine learning pipeline includes:

- **Numerical features:** Median imputation and StandardScaler normalization
- **Categorical features:** Most-frequent-value imputation and OneHotEncoder
- **Class imbalance:** SMOTE oversampling
- **Classifier:** Gradient Boosting

The preprocessing steps and classifier are packaged together in the saved pipeline, allowing the application to receive input features and perform the required transformations automatically.

---

## 🔬 MLflow Experiment Tracking

MLflow is used to track machine learning experiments and support model comparison throughout development.

### Tracked metrics

- Cross-validation F1-score
- Validation F1-score
- Test accuracy
- Test precision
- Test recall
- Test F1-score
- ROC-AUC
- Model size
- Training time
- Prediction time

MLflow provides an experiment-tracking environment for recording model metrics and comparing training runs.

Benchmark results are exported into `neo_model_comparison.csv`, which is also used by the Streamlit model-performance dashboard.

---

## 🖥️ Streamlit Web Application

The Streamlit application provides three major modules.

### 🎯 1. NEO Hazard Prediction

- Enter NEO identification details
- Provide physical and orbital characteristics
- Run the trained Gradient Boosting pipeline
- Receive a potentially hazardous or non-hazardous classification
- Review the submitted input features

### 📁 2. Dataset Explorer

- Explore the NEO dataset
- View dataset samples
- Review dataset dimensions
- Inspect key information
- Visualize hazardous versus non-hazardous class distribution

### 📊 3. Model Performance Dashboard

- Compare multiple classification algorithms
- View model evaluation metrics
- Compare models across selected metrics
- Explore F1-score-based model selection
- Review model performance and computational cost
- Understand why the final model was selected

---

## 📂 Project Repository Structure

```text
NEO-Hazard-Model-Lab/
│
├── models/
│   └── Gradient_Boosting_pipeline.pkl
│
├── app.py
├── neo.csv
├── neo_model_comparison.csv
├── neo_hazard_mlflow_pipeline.py
├── test_results.json
├── requirements.txt
├── .gitignore
└── README.md
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit web application |
| `neo.csv` | NEO dataset |
| `neo_model_comparison.csv` | Model benchmarking and comparison results |
| `neo_hazard_mlflow_pipeline.py` | Training, evaluation, benchmarking, and MLflow tracking pipeline |
| `models/Gradient_Boosting_pipeline.pkl` | Serialized selected model and preprocessing pipeline |
| `test_results.json` | Stored model evaluation results |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes virtual environments and unwanted local files |

> Note: Update the model filename in this section if your actual saved artifact uses a different name.

---

## ⚡ Quick Start Guide

### 1. Clone the repository

```bash
git clone https://github.com/bipin-2004/NEO-Hazard-Model-Lab_ML-flow.git

cd NEO-Hazard-Model-Lab_ML-flow
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Open the application in your browser at the local URL provided by Streamlit, typically:

```text
http://localhost:8501
```

---

## ☁️ Live Deployment

The application is deployed using Streamlit Community Cloud.

- **Platform:** Streamlit Community Cloud
- **Repository:** GitHub
- **Application:** Streamlit
- **Selected Model:** Gradient Boosting

🔗 **Live Application:**

https://neo-hazard-model-labml-flow-5wfvm3wgtv4kmrphamndfn.streamlit.app/

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Class Imbalance Handling | Imbalanced-learn, SMOTE |
| Experiment Tracking | MLflow |
| Model Serialization | Pickle |
| Visualization | Streamlit Charts |
| Web Application | Streamlit |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

---

## 🎯 Project Objectives

- Develop a binary classification system for potentially hazardous Near-Earth Objects.
- Evaluate multiple classification algorithms using consistent metrics.
- Investigate the effects of class imbalance on model performance.
- Track experiments and evaluation results using MLflow.
- Implement a structured model-selection strategy based on validation performance and computational cost.
- Build an interactive interface for model inference and benchmarking.
- Deploy the selected machine learning pipeline as a web application.

---

## 🔮 Future Improvements

- Perform additional validation to investigate the difference between validation and test performance.
- Explore hyperparameter optimization and more robust cross-validation strategies.
- Improve model interpretability using SHAP or feature importance analysis.
- Evaluate different imbalance-handling strategies and classification thresholds.
- Automate model retraining and evaluation.
- Introduce model monitoring and performance-drift tracking.
- Improve deployment reliability through CI/CD workflows.

---

## ⚠️ Disclaimer

This application is an educational machine learning demonstration. Predictions are based on the dataset and trained model and should not be used as a substitute for official astronomical observations, NASA monitoring systems, or professional planetary-defense assessments.

---

## 👨‍💻 Author

**Bipin Satyankar Polisetti**

B.Tech — Computer Science & Data Science

GitHub: [bipin-2004](https://github.com/bipin-2004)

---

*Built as an end-to-end machine learning project combining model benchmarking, validation-based selection, cost-aware optimization, experiment tracking, and web-based inference.*
