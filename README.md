# Question 1: Random Forest Classification & Healthcare Analytics Portal

## Quick Start (Windows)
1. Double-click `run_portal.bat`.
2. Dependencies (`flask`, `pandas`, `numpy`, `scikit-learn`, `openpyxl`) install automatically.
3. Your browser opens `http://127.0.0.1:5000` with the interactive Nothing OS-inspired Light/Dark healthcare analytics dashboard.

## Tasks Covered
1. **Dataset Loading & Exploration:** Loads patient records from `data/healthcare_dataset.csv` and summarizes clinical, demographic, and billing attributes.
2. **Preprocessing & Feature Engineering:** Cleans missing/inconsistent entries, encodes categorical clinical variables, scales numerical features, and performs stratified train-test splitting.
3. **Random Forest Modeling:** Trains an ensemble `RandomForestClassifier` with configurable hyperparameters (`n_estimators`, `max_depth`, `criterion`, `random_state`) for multi-class clinical outcome prediction.
4. **Model Evaluation & Diagnostics:** Computes Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC/AUC metrics across target classes.
5. **Feature Importance & Interpretability:** Ranks top predictive clinical and demographic drivers using Gini/Entropy feature importance scores.
6. **Interactive Visualizations & Inference:** Interactive feature-importance bar charts, confusion matrix heatmaps, class distribution plots, and a real-time patient risk prediction form.
7. **Presented Outputs:** Complete classification summary tables plus downloadable `.xlsx` and `.html` analytical reports (`templates/report_export.html`).
```[cite: 1]
