import os
import sys

import joblib
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.features import FEATURE_COLS, engineer_features


TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "JPM", "BAC", "JNJ",
    "PFE", "WMT", "COST", "KO", "XOM",
    "CVX", "SPY", "QQQ", "DIA", "^GSPC"
]

START_DATE = "2018-01-01"


def download_data(ticker):
    return yf.download(
        ticker,
        start=START_DATE,
        progress=False,
        auto_adjust=True
    )


def build_dataset():
    all_data = []

    for ticker in TICKERS:
        print(f"Downloading {ticker}...")

        try:
            raw_data = download_data(ticker)

            if raw_data.empty:
                print(f"Skipping {ticker}: no data")
                continue

            data = engineer_features(raw_data)

            if data.empty:
                print(f"Skipping {ticker}: no features")
                continue

            data["Ticker"] = ticker
            all_data.append(data)

            print(f"{ticker}: {len(data)} rows")

        except Exception as e:
            print(f"Failed {ticker}: {e}")

    if not all_data:
        raise RuntimeError("No data was downloaded.")

    return pd.concat(all_data)


def time_split(data):
    data = data.sort_index()

    train_end = int(len(data) * 0.70)
    validation_end = int(len(data) * 0.85)

    train_data = data.iloc[:train_end]
    validation_data = data.iloc[train_end:validation_end]
    test_data = data.iloc[validation_end:]

    return train_data, validation_data, test_data


def train_models(train_data):
    X_train = train_data[FEATURE_COLS]

    y_vol = train_data["Target_Vol"]
    y_risk = train_data["Extreme_Risk_Event"]

    vol_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    risk_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    vol_model.fit(X_train, y_vol)
    risk_model.fit(X_train, y_risk)

    return vol_model, risk_model


def save_models(vol_model, risk_model):
    os.makedirs("artifacts", exist_ok=True)

    joblib.dump(
        vol_model,
        "artifacts/vol_model.joblib"
    )

    joblib.dump(
        risk_model,
        "artifacts/tail_risk_model.joblib"
    )

    joblib.dump(
        FEATURE_COLS,
        "artifacts/feature_cols.joblib"
    )


if __name__ == "__main__":
    dataset = build_dataset()

    print("\nDataset Summary")
    print("----------------")
    print(f"Total rows: {len(dataset)}")
    print(f"Tickers: {dataset['Ticker'].nunique()}")

    train_data, validation_data, test_data = time_split(dataset)

    print("\nTime Split")
    print("----------")
    print(f"Training: {len(train_data)}")
    print(f"Validation: {len(validation_data)}")
    print(f"Test: {len(test_data)}")

    print("\nTraining models...")

    vol_model, risk_model = train_models(train_data)

    save_models(vol_model, risk_model)

    test_data.to_csv(
    "artifacts/test_data.csv",
    index=True
)

    print("\nTraining complete.")
    print("Models saved in artifacts/")