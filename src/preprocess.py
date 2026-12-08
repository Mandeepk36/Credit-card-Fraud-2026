import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler

DATA_PATH = Path("data/credit_card_fraud_2026.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    # 1. Identify target column
    target_col = "is_fraud" if "is_fraud" in df.columns else [
        c for c in df.columns if "fraud" in c.lower()
    ][0]

    # 2. Drop ID / high-cardinality columns that cause memorisation
    drop_cols = [target_col]
    for col in df.columns:
        if col == target_col:
            continue
        if "id" in col.lower() or (
            df[col].dtype == "object" and df[col].nunique() > 30
        ):
            drop_cols.append(col)

    X = df.drop(columns=drop_cols).copy()
    y = df[target_col].astype(int)

    print(f"Dropped non-predictive columns : {drop_cols}")
    print(f"Remaining predictive features  : {X.shape[1]}")

    # 3. Stratified 80/20 Train-Test Split (BEFORE any scaling or SMOTE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 4. Separate numeric and categorical feature columns
    numeric_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # 5. Build ColumnTransformer (RobustScaler handles outliers in amounts)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )

    # Fit ONLY on X_train, then transform both X_train and X_test
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    # 6. Apply SMOTE ONLY to the training set
    print("\n--- Class Distribution Before SMOTE (Train Set) ---")
    print(f"Legitimate (0): {(y_train == 0).sum():,} | Fraud (1): {(y_train == 1).sum():,}")

    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(
        X_train_processed, y_train
    )

    print("\n--- Class Distribution After SMOTE (Train Set) ---")
    print(
        f"Legitimate (0): {(y_train_balanced == 0).sum():,} | "
        f"Fraud (1): {(y_train_balanced == 1).sum():,}"
    )
    print("\n--- Untouched Test Set (Real-World Ratio Preserved) ---")
    print(f"Legitimate (0): {(y_test == 0).sum():,} | Fraud (1): {(y_test == 1).sum():,}")

    # 7. Save preprocessor, processed splits, and raw feature schema for Streamlit
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    joblib.dump(
        {
            "X_train_raw": X_train_processed,
            "y_train_raw": y_train.to_numpy(),
            "X_train_smote": X_train_balanced,
            "y_train_smote": y_train_balanced.to_numpy(),
            "X_test": X_test_processed,
            "y_test": y_test.to_numpy(),
            "feature_names": feature_names,
        },
        MODELS_DIR / "processed_data.joblib",
    )

    # Save column metadata (min, median, max, categories) for the Phase 5 dashboard form
    schema = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "numeric_stats": {
            col: {
                "min": float(X_train[col].min()),
                "median": float(X_train[col].median()),
                "max": float(X_train[col].max()),
            }
            for col in numeric_cols
        },
        "categorical_options": {
            col: sorted(X_train[col].dropna().unique().tolist())
            for col in categorical_cols
        },
    }
    with open(MODELS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    print("\nSaved preprocessor.joblib, processed_data.joblib, and feature_schema.json into models/")


if __name__ == "__main__":
    main()