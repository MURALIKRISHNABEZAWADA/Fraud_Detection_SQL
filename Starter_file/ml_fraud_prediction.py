"""Machine-learning fraud prediction for the bundled transaction data.

The original analysis flags suspicious transactions with single-variable
thresholds. This module adds an unsupervised Isolation Forest model so the
prediction can use transaction amount, time, cardholder behavior, merchant
behavior, and merchant category together.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"
SEED_PATH = PROJECT_ROOT / "SQL" / "seed.sql"

BASE_FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "hour",
    "day_of_week",
    "month",
    "is_early_morning",
    "cardholder_tx_count",
    "card_tx_count",
    "merchant_tx_count",
    "category_tx_count",
    "cardholder_mean_amount",
    "merchant_mean_amount",
    "category_mean_amount",
    "amount_vs_cardholder_avg",
    "amount_vs_merchant_avg",
    "small_txn_count_by_cardholder",
]

DISPLAY_COLUMNS = [
    "transaction_id",
    "date",
    "cardholder_id",
    "cardholder_name",
    "card",
    "merchant",
    "category",
    "amount",
    "ml_fraud_score",
    "ml_outlier",
]


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV with a clearer error when project data is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required data file: {path}")
    return pd.read_csv(path, **kwargs)


def _parse_credit_cards_from_seed(seed_path: Path = SEED_PATH) -> pd.DataFrame:
    """Parse exact card-to-cardholder mappings from SQL seed data.

    The provided credit_card.csv stores large card numbers in scientific
    notation, which loses precision. The SQL seed keeps the exact values used
    by transaction.csv, so it is the safest source for this relationship.
    """
    if not seed_path.exists():
        return pd.DataFrame(columns=["card", "id_card_holder"])

    seed_sql = seed_path.read_text(encoding="utf-8")
    match = re.search(
        r"INSERT INTO credit_card VALUES\s*(?P<values>.*?);",
        seed_sql,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return pd.DataFrame(columns=["card", "id_card_holder"])

    rows = re.findall(r"\(\s*'?(\d+)'?\s*,\s*(\d+)\s*\)", match.group("values"))
    return pd.DataFrame(rows, columns=["card", "id_card_holder"]).astype(
        {"card": "string", "id_card_holder": "int64"}
    )


def load_transactions(
    data_dir: Path | str = DATA_DIR,
    seed_path: Path | str = SEED_PATH,
) -> pd.DataFrame:
    """Load and join transactions, cardholders, merchants, and categories."""
    data_dir = Path(data_dir)
    seed_path = Path(seed_path)

    transactions = _read_csv(
        data_dir / "transaction.csv",
        dtype={"card": "string", "id_merchant": "int64"},
        parse_dates=["date"],
    ).rename(columns={"id": "transaction_id"})
    transactions["amount"] = pd.to_numeric(transactions["amount"], errors="coerce")

    merchants = _read_csv(data_dir / "merchant.csv").rename(
        columns={"id": "id_merchant", "name": "merchant"}
    )
    categories = _read_csv(data_dir / "merchant_category.csv").rename(
        columns={"id": "id_merchant_category", "name": "category"}
    )
    cardholders = _read_csv(data_dir / "card_holder.csv").rename(
        columns={"id": "cardholder_id", "name": "cardholder_name"}
    )

    credit_cards = _parse_credit_cards_from_seed(seed_path)
    if credit_cards.empty:
        credit_cards = _read_csv(data_dir / "credit_card.csv", dtype={"card": "string"})
    credit_cards = credit_cards.rename(columns={"id_card_holder": "cardholder_id"})

    joined = (
        transactions.merge(merchants, on="id_merchant", how="left")
        .merge(categories, on="id_merchant_category", how="left")
        .merge(credit_cards, on="card", how="left")
        .merge(cardholders, on="cardholder_id", how="left")
    )

    missing_holders = joined["cardholder_id"].isna().sum()
    if missing_holders:
        raise ValueError(
            f"{missing_holders} transactions could not be matched to a cardholder. "
            "Check the credit card source data."
        )

    return joined.sort_values("date").reset_index(drop=True)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return (numerator / denominator).replace([np.inf, -np.inf], np.nan).fillna(0)


def add_behavior_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Create model features that capture amount, timing, and behavior."""
    featured = transactions.copy()
    featured["date"] = pd.to_datetime(featured["date"])
    featured["category"] = featured["category"].fillna("unknown")

    featured["amount_log"] = np.log1p(featured["amount"].clip(lower=0))
    featured["hour"] = featured["date"].dt.hour
    featured["day_of_week"] = featured["date"].dt.dayofweek
    featured["month"] = featured["date"].dt.month
    featured["is_early_morning"] = featured["hour"].between(7, 9).astype(int)

    featured["cardholder_tx_count"] = featured.groupby("cardholder_id")[
        "transaction_id"
    ].transform("count")
    featured["card_tx_count"] = featured.groupby("card")["transaction_id"].transform(
        "count"
    )
    featured["merchant_tx_count"] = featured.groupby("id_merchant")[
        "transaction_id"
    ].transform("count")
    featured["category_tx_count"] = featured.groupby("category")[
        "transaction_id"
    ].transform("count")

    featured["cardholder_mean_amount"] = featured.groupby("cardholder_id")[
        "amount"
    ].transform("mean")
    featured["merchant_mean_amount"] = featured.groupby("id_merchant")[
        "amount"
    ].transform("mean")
    featured["category_mean_amount"] = featured.groupby("category")[
        "amount"
    ].transform("mean")

    featured["amount_vs_cardholder_avg"] = _safe_ratio(
        featured["amount"], featured["cardholder_mean_amount"]
    )
    featured["amount_vs_merchant_avg"] = _safe_ratio(
        featured["amount"], featured["merchant_mean_amount"]
    )
    featured["small_txn_count_by_cardholder"] = (
        featured["amount"].lt(2).groupby(featured["cardholder_id"]).transform("sum")
    )

    return featured


def build_feature_matrix(transactions: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return numeric model features, including one-hot merchant categories."""
    featured = add_behavior_features(transactions)
    category_features = pd.get_dummies(
        featured["category"], prefix="category", dtype="int64"
    )
    model_features = pd.concat(
        [featured[BASE_FEATURE_COLUMNS], category_features], axis=1
    ).fillna(0)
    return model_features, list(model_features.columns)


def predict_fraud_transactions(
    transactions: pd.DataFrame | None = None,
    *,
    data_dir: Path | str = DATA_DIR,
    seed_path: Path | str = SEED_PATH,
    contamination: float = 0.035,
    random_state: int = 42,
) -> pd.DataFrame:
    """Score transactions with an Isolation Forest anomaly detector.

    Returns the original transaction data plus:
      - ml_anomaly_value: raw anomaly value; larger means more unusual
      - ml_fraud_score: percentile score from 0 to 100; larger means higher risk
      - ml_outlier: model prediction flag
    """
    if not 0 < contamination < 0.5:
        raise ValueError("contamination must be greater than 0 and less than 0.5")

    if transactions is None:
        transactions = load_transactions(data_dir=data_dir, seed_path=seed_path)

    model_features, feature_columns = build_feature_matrix(transactions)
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    contamination=contamination,
                    n_estimators=300,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(model_features)

    anomaly_value = -model.decision_function(model_features)
    predictions = transactions.copy()
    predictions["ml_anomaly_value"] = anomaly_value
    predictions["ml_fraud_score"] = (
        pd.Series(anomaly_value).rank(method="average", pct=True).to_numpy() * 100
    ).round(2)
    predictions["ml_outlier"] = model.predict(model_features) == -1
    predictions["ml_feature_count"] = len(feature_columns)

    return predictions.sort_values(
        ["ml_fraud_score", "amount"], ascending=[False, False]
    ).reset_index(drop=True)


def save_predictions(
    output_path: Path | str,
    *,
    top_n: int | None = None,
    contamination: float = 0.035,
) -> pd.DataFrame:
    """Generate predictions and write them to a CSV file."""
    predictions = predict_fraud_transactions(contamination=contamination)
    if top_n is not None:
        predictions = predictions.head(top_n)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    return predictions


def _format_preview(predictions: pd.DataFrame, columns: Iterable[str]) -> str:
    available_columns = [column for column in columns if column in predictions.columns]
    return predictions.loc[:, available_columns].to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score credit-card transactions with an ML anomaly model."
    )
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Number of highest-risk transactions to print.",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.035,
        help="Expected fraction of anomalous transactions.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV path for saving all scored transactions.",
    )
    args = parser.parse_args()

    predictions = predict_fraud_transactions(contamination=args.contamination)
    if args.output:
        predictions.to_csv(args.output, index=False)

    outlier_count = int(predictions["ml_outlier"].sum())
    print(f"Scored {len(predictions):,} transactions.")
    print(f"ML outliers flagged: {outlier_count:,}")
    print(_format_preview(predictions.head(args.top), DISPLAY_COLUMNS))


if __name__ == "__main__":
    main()
