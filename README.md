# ☄️ NEO Hazard Model Lab — Asteroid Hazard Prediction & ML Model Benchmarking

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![MLflow](https://img.shields.io/badge/Experiment%20Tracking-MLflow-blue)
![Streamlit](https://img.shields.io/badge/Web%20App-Streamlit-red)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-yellow)
![Status](https://img.shields.io/badge/Deployment-Streamlit%20Cloud-brightgreen)

An end-to-end Machine Learning project for predicting whether a Near-Earth Object (NEO) is potentially hazardous based on its orbital and physical characteristics. The project benchmarks multiple classification algorithms, tracks experiments using MLflow, applies data preprocessing and imbalance handling, and deploys the selected model through an interactive Streamlit web application.

---

## 🚀 Key Performance Highlights

The Linear SVM model was selected based on its performance in the model benchmarking experiments.

| Metric | Linear SVM Performance | Result |
|---|---:|---|
| Test Accuracy | 99.14% | Excellent |
| Test F1-Score | 95.35% | Strong |
| Test Precision | 100.00% | No false positives in test predictions |
| Test Recall | 91.12% | Detected most hazardous objects |
| Test ROC-AUC | 99.84% | Excellent discrimination |
| Cross-Validation F1 | 70.01% | Requires further validation |

> Test performance is based on the evaluation results from the current experiment. The difference between cross-validation and test F1 is notable and warrants further investigation before treating the model as a reliable operational hazard assessment system.

---

## 🏗️ Machine Learning Workflow

The project follows a complete ML workflow:

1. Dataset loading and inspection
2. Data preprocessing and transformation
3. Numerical feature scaling
4. Categorical feature encoding
5. Class imbalance handling using SMOTE
6. Training multiple classification algorithms
7. Cross-validation and test evaluation
8. Experiment tracking using MLflow
9. Model comparison and selection
10. Deployment through Streamlit

---

## 🏆 Model Comparison & Benchmarking

Multiple classification algorithms were evaluated using cross-validation and test-set metrics to compare their predictive performance.

### Model Leaderboard

| Model | CV F1 | Accuracy | Precision | Recall | Test F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 🏆 Linear SVM | 0.7001 | 0.9914 | 1.0000 | 0.9112 | 0.9984 |
| Logistic Regression | 0.6821 | 0.9900 | 0.9698 | 0.9259 | 0.9977 |
| Decision Tree | 0.5536 | 0.9005 | 0.4937 | 0.8897 | 0.9282 |
| Random Forest | 0.5492 | 0.8762 | 0.4365 | 0.9372 | 0.9664 |
| KNN | 0.4037 | 0.8521 | 0.3968 | 0.9994 | 0.9415 |
| Gradient Boosting | 0.5044 | 0.8157 | 0.3441 | 0.9859 | 0.9542 |

### Model Selection

Linear SVM was selected as the model for deployment because it achieved the highest test F1-score among the evaluated models, with a strong balance between precision and recall.

- **Precision:** 1.00 — predicted hazardous objects were correct in the test set.
- **Recall:** 0.9112 — the model detected approximately 91.12% of actual hazardous objects.
- **F1-score:** 0.9535 — strong balance between precision and recall.

The project prioritizes evaluating hazardous-object detection rather than accuracy alone, since the dataset contains imbalanced classes.

---

## 🧠 Feature & Data Processing Pipeline

The model uses physical and orbital characteristics of Near-Earth Objects.

### Features used for prediction

| Feature | Description |
|---|---|
| `id` | NEO identifier |
| `name` | Asteroid/NEO designation |
| `est_diameter_min` | Estimated minimum diameter |
| `est_diameter_max` | Estimated maximum diameter |
| `relative_velocity` | Relative velocity of the object |
| `miss_distance` | Distance of closest approach |
| `orbiting_body` | Orbiting-body classification |
| `sentry_object` | Sentry monitoring indicator |
| `absolute_magnitude` | Absolute magnitude of the object |

### Preprocessing Pipeline

The trained model incorporates preprocessing steps:

- **Numerical features:** Median imputation and StandardScaler normalization
- **Categorical features:** Most-frequent-value imputation and OneHotEncoder
- **Class imbalance:** SMOTE oversampling
- **Classifier:** Linear SVM

Preprocessing and model prediction are packaged together in the saved pipeline, allowing the application to accept raw input features without manually repeating the transformations.

---

## 🔬 MLflow Experiment Tracking

MLflow is used to track and compare machine learning experiments.

The project records model evaluation metrics and experiment results, enabling comparison of different algorithms.

### Tracked model metrics

- Cross-validation F1-score
- Test accuracy
- Test precision
- Test recall
- Test F1-score
- ROC-AUC

### Experiment comparison

The benchmark results are exported into `neo_model_comparison.csv` and used in the Streamlit model-performance dashboard.

MLflow provides the experiment-tracking environment used during model development, while the Streamlit application provides a user-friendly interface for viewing model comparisons.

---

## 🖥️ Streamlit Web Application

The deployed Streamlit dashboard provides three major modules:

### 🎯 1. NEO Hazard Prediction

- Enter asteroid identification details.
- Provide physical and orbital characteristics.
- Run the trained Linear SVM pipeline.
- Obtain a prediction indicating whether the NEO is classified as potentially hazardous or non-hazardous.
- Review the submitted input information.

### 📁 2. Dataset Explorer

- Explore the NEO dataset.
- View dataset samples.
- Review dataset dimensions and key information.
- Visualize hazardous versus non-hazardous object distribution.

### 📊 3. Model Performance Dashboard

- Compare multiple trained classification algorithms.
- View test F1-score and evaluation metrics.
- Compare models across selected metrics.
- Identify the best-performing model based on test F1-score.

---

## 📂 Project Repository Structure

```text
NEO-Hazard-Model-Lab/
│
├── models/
│   └── Linear_SVM_pipeline.pkl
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
| `neo_model_comparison.csv` | Model benchmarking metrics |
| `neo_hazard_mlflow_pipeline.py` | ML training, evaluation, and MLflow experiment pipeline |
| `models/Linear_SVM_pipeline.pkl` | Serialized trained preprocessing and classification pipeline |
| `test_results.json` | Stored evaluation results |
| `requirements.txt` | Runtime Python dependencies |
| `.gitignore` | Excludes environment and local tracking files |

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

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local application:

```text
http://localhost:8501
```

---

## ☁️ Live Deployment

The application is deployed using **Streamlit Community Cloud**.

- **Platform:** Streamlit Community Cloud
- **Repository:** GitHub
- **Application:** Streamlit
- **Model:** Linear SVM Pipeline

🔗 **Live Application:** https://neo-hazard-model-labml-flow-5wfvm3wgtv4kmrphamndfn.streamlit.app/

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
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
- Evaluate multiple machine learning algorithms using consistent metrics.
- Explore the impact of class imbalance on model performance.
- Track and compare machine learning experiments with MLflow.
- Build an interactive interface for model inference.
- Deploy the trained model as an accessible web application.

---

## ⚠️ Disclaimer

This application is an educational and machine learning demonstration project. Predictions are based on the dataset and trained model, and should not be used as a substitute for official astronomical observations, NASA monitoring systems, or professional planetary-defense assessments.

---

## 👨‍💻 Author

**Bipin Satyankar Polisetti**

B.Tech — Computer Science & Data Science

GitHub: [bipin-2004](https://github.com/bipin-2004)

---

*Built as a machine learning project combining model experimentation, evaluation, experiment tracking, and web-based inference.*
