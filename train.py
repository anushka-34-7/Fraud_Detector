
from pathlib import Path
import os

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# File paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = Path(
    os.getenv("DATA_PATH", BASE_DIR / "upi_fraud_dataset.csv")
)

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", BASE_DIR / "model.joblib")
)


# Features and target
FEATURE_COLS = [
    "amount",
    "location",
    "merchant_category",
    "hour",
    "sender_id",
    "receiver_id",
]

TARGET_COL = "is_fraud"

CAT_COLS = ["location", "merchant_category"]

NUM_COLS = [
    "amount",
    "hour",
    "sender_id",
    "receiver_id",
]


def build_features(df):

    out = df.copy()

    # Extract hour from timestamp
    if "timestamp" not in out.columns:
        raise ValueError("Dataset must contain a timestamp column.")

    ts = pd.to_datetime(out["timestamp"], errors="coerce")

    out["hour"] = ts.dt.hour

    if out["hour"].isna().any():
        raise ValueError("Dataset contains invalid timestamps.")

    out["hour"] = out["hour"].astype(int)

    return out[FEATURE_COLS]


def main():

    # Check dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "timestamp",
        "amount",
        "location",
        "merchant_category",
        "sender_id",
        "receiver_id",
        TARGET_COL,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    # Prepare data
    X = build_features(df)

    y = pd.to_numeric(
        df[TARGET_COL], errors="raise"
    ).astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Dataset must contain both genuine (0) and fraud (1) transactions."
        )

    print("\nDataset distribution:")
    print(y.value_counts())

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CAT_COLS,
            ),
            (
                "num",
                StandardScaler(),
                NUM_COLS,
            ),
        ]
    )

    # Classification model
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    # Complete pipeline
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("clf", clf),
    ])

    # Train model
    print("\nTraining model...")

    pipeline.fit(X_train, y_train)

    # Identify fraud class
    classes = list(pipeline.classes_)

    if 1 not in classes:
        raise ValueError("Fraud class 1 not found.")

    fraud_index = classes.index(1)

    # Evaluate model
    probabilities = pipeline.predict_proba(X_test)[
        :, fraud_index
    ]

    predictions = (probabilities >= 0.5).astype(int)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            digits=4,
            zero_division=0,
        )
    )

    print(
        "ROC-AUC:",
        round(
            roc_auc_score(
                y_test,
                probabilities,
            ),
            4,
        ),
    )

    # Save complete model bundle
    bundle = {
        "pipeline": pipeline,
        "features": FEATURE_COLS,
        "fraud_class": 1,
        "locations": sorted(
            df["location"].dropna().unique().tolist()
        ),
        "merchant_categories": sorted(
            df["merchant_category"].dropna().unique().tolist()
        ),
    }

    joblib.dump(bundle, MODEL_PATH)

    print("\nModel training completed!")
    print(f"Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()
