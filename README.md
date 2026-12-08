# 🛡️ Credit Card Fraud Detection & Risk Analytics Dashboard

An end-to-end machine learning pipeline and interactive **Streamlit + Plotly** web application built to detect fraudulent credit card transactions under severe class imbalance (**1.70% fraud rate** across 20,000 transactions).

## 📌 Key Highlights
- **Leakage-Free Preprocessing:** Stratified 80/20 train-test split, outlier-resistant `RobustScaler`, One-Hot Encoding, and **SMOTE** applied strictly on training folds.
- **Multi-Model Benchmarking:** Experimental comparison across **Logistic Regression**, **Random Forest**, **XGBoost (SMOTE)**, and **XGBoost (Class-Weighted)** evaluated using **PR-AUC**, **ROC-AUC**, **Precision**, **Recall**, and **F1-Score**.
- **Business Threshold Optimisation:** Automated precision-recall cutoff tuning to balance fraud catch rate (Recall) against customer false alarms (False Positives).
- **Interactive 3-Tab Dashboard:** Real-time transaction risk scorer with probability gauge, batch CSV scoring, confusion matrix, feature importance rankings, and dynamic threshold controls.

## 🗂️ Project Architecture
```text
credit-card-fraud-2026/
├── data/
│   └── credit_card_fraud_2026.csv   # 20,000 transactions, 26 features
├── notebooks/
│   └── 01_eda.ipynb                 # Interactive exploratory data analysis
├── src/
│   ├── verify_data.py               # Schema & data integrity check
│   ├── run_eda.py                   # Standalone browser EDA charts
│   ├── preprocess.py                # Stratified split, scaling, encoding & SMOTE
│   └── train_models.py              # Model training, threshold tuning & export
├── models/
│   ├── preprocessor.joblib          # Fitted ColumnTransformer pipeline
│   ├── best_model.joblib            # Champion classifier
│   ├── feature_schema.json          # Feature ranges & categories for UI
│   └── evaluation_results.json      # Benchmark metrics, curves & importances
├── app.py                           # 3-tab Streamlit + Plotly web application
└── requirements.txt                 # Python dependencies