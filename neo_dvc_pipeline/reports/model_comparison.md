# NEO Hazard Model Comparison

| Model | Size MB | Train time s | Predict ms | Train F1 % | Val F1 % | F1 Gap % | Train Acc % | Val Acc % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 14.609 | 12.1945 | 26.4861 | 49.97 | 48.84 | 1.12 | 81.07 | 81.62 | Yes | finalist_runner_up |
| Gradient Boosting | 1.0052 | 41.5453 | 1.4159 | 48.55 | 48.25 | 0.31 | 79.86 | 80.5 | Yes | champion |
| Decision Tree | 0.6425 | 0.6731 | 1.4362 | 47.71 | 47.72 | -0.01 | 79.16 | 79.35 | Yes | eligible_but_below_score_tolerance |
| KNN | 13.5096 | 0.1935 | 19.3233 | 53.64 | 46.72 | 6.92 | 83.49 | 80.61 | No | rejected_f1_gap_>=5.0% |
| Logistic Regression | 0.6234 | 0.3143 | 1.4364 | 45.67 | 45.67 | 0.01 | 78.5 | 78.51 | Yes | eligible_but_below_score_tolerance |
| Linear SVM | 0.6233 | 0.2461 | 1.8761 | 45.32 | 45.2 | 0.12 | 77.64 | 77.62 | Yes | eligible_but_below_score_tolerance |

**Champion:** Gradient Boosting
