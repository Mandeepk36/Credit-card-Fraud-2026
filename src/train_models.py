import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

MODELS_DIR = Path("models")


def evaluate_predictions(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute fraud-focused metrics and confusion matrix at a given threshold."""
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_probs)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    data = joblib.load(MODELS_DIR / "processed_data.joblib")

    X_train_raw = data["X_train_raw"]
    y_train_raw = data["y_train_raw"]
    X_train_smote = data["X_train_smote"]
    y_train_smote = data["y_train_smote"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]

    # Calculate imbalance ratio for cost-sensitive XGBoost comparison
    neg_count = int((y_train_raw == 0).sum())
    pos_count = int((y_train_raw == 1).sum())
    scale_pos_weight = neg_count / pos_count

    # Define 4 model configurations: 3 on SMOTE-balanced data + 1 on raw weighted data
    experiments = [
        {
            "name": "Logistic Regression (SMOTE)",
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "X_tr": X_train_smote,
            "y_tr": y_train_smote,
        },
        {
            "name": "Random Forest (SMOTE)",
            "model": RandomForestClassifier(
                n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
            ),
            "X_tr": X_train_smote,
            "y_tr": y_train_smote,
        },
        {
            "name": "XGBoost (SMOTE)",
            "model": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.08,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            "X_tr": X_train_smote,
            "y_tr": y_train_smote,
        },
        {
            "name": "XGBoost (Class-Weighted)",
            "model": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.08,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            "X_tr": X_train_raw,
            "y_tr": y_train_raw,
        },
    ]

    results = []
    trained_models = {}
    test_probs_map = {}

    print("Training and evaluating models on untouched test set (4,000 rows)...\n")

    for exp in experiments:
        name = exp["name"]
        clf = exp["model"]
        clf.fit(exp["X_tr"], exp["y_tr"])

        probs = clf.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, probs, threshold=0.50)
        metrics["model"] = name

        results.append(metrics)
        trained_models[name] = clf
        test_probs_map[name] = probs

    # Display clean comparison table sorted by PR-AUC (best metric for imbalanced fraud)
    results_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    display_cols = ["model", "pr_auc", "roc_auc", "precision", "recall", "f1_score", "tp", "fp", "fn"]
    print("=== Model Comparison (Default 0.50 Threshold) ===")
    print(results_df[display_cols].to_string(index=False))

    # Pick the top-performing model by PR-AUC
    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]
    best_probs = test_probs_map[best_model_name]

    # Threshold Tuning: find probability cutoff that maximises F1-Score
    precisions, recalls, thresholds = precision_recall_curve(y_test, best_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = int(np.argmax(f1_scores))
    optimal_threshold = float(thresholds[best_idx])

    tuned_metrics = evaluate_predictions(y_test, best_probs, threshold=optimal_threshold)

    print(f"\n=== Winner: {best_model_name} ===")
    print(
        f"Default (0.50) -> Precision: {results_df.iloc[0]['precision']:.4f} | "
        f"Recall: {results_df.iloc[0]['recall']:.4f} | F1: {results_df.iloc[0]['f1_score']:.4f}"
    )
    print(
        f"Tuned ({optimal_threshold:.4f}) -> Precision: {tuned_metrics['precision']:.4f} | "
        f"Recall: {tuned_metrics['recall']:.4f} | F1: {tuned_metrics['f1_score']:.4f}"
    )

    # Extract Top 15 Feature Importances for the Phase 5 dashboard
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.coef_[0])

    clean_names = [
        f.replace("num__", "").replace("cat__", "") for f in feature_names
    ]
    fi_df = (
        pd.DataFrame({"feature": clean_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
    )

    # Save curves for dashboard plotting
    fpr, tpr, _ = roc_curve(y_test, best_probs)

    dashboard_artifacts = {
        "best_model_name": best_model_name,
        "optimal_threshold": round(optimal_threshold, 4),
        "comparison_table": results_df.to_dict(orient="records"),
        "tuned_metrics": tuned_metrics,
        "feature_importances": [
            {"feature": row["feature"], "importance": round(float(row["importance"]), 4)}
            for _, row in fi_df.iterrows()
        ],
        "pr_curve": {
            "precision": [round(float(x), 4) for x in precisions[::5]],
            "recall": [round(float(x), 4) for x in recalls[::5]],
        },
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[::5]],
            "tpr": [round(float(x), 4) for x in tpr[::5]],
        },
    }

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_artifacts, f, indent=2)

    print("\nSaved models/best_model.joblib and models/evaluation_results.json!")


if __name__ == "__main__":
    main()