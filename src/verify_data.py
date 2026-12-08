from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/credit_card_fraud_2026.csv")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place credit_card_fraud_2026.csv inside data/."
        )

    df = pd.read_csv(DATA_PATH)
    target_col = "is_fraud" if "is_fraud" in df.columns else df.columns[-1]

    fraud_count = int(df[target_col].sum())
    fraud_pct = df[target_col].mean() * 100

    print("=== Dataset Verification Passed ===")
    print(f"Shape         : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Target column : '{target_col}'")
    print(f"Fraud cases   : {fraud_count:,} ({fraud_pct:.2f}%)")
    print("\nColumns:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col} ({dtype})")


if __name__ == "__main__":
    main()