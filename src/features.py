import numpy as np
import pandas as pd


FEATURE_COLS = [
    "Returns",
    "Return_Lag1",
    "Return_Lag2",
    "Vol_10d",
    "Vol_30d",
    "RSI",
]


def engineer_features(raw_data: pd.DataFrame) -> pd.DataFrame:

    df = pd.DataFrame(index=raw_data.index)

    df["Close"] = raw_data["Close"].squeeze()
    df["High"] = raw_data["High"].squeeze()
    df["Low"] = raw_data["Low"].squeeze()

    # Daily return
    df["Returns"] = df["Close"].pct_change()

    # Previous returns
    df["Return_Lag1"] = df["Returns"].shift(1)
    df["Return_Lag2"] = df["Returns"].shift(2)

    # Volatility
    df["Vol_10d"] = df["Returns"].rolling(10).std()
    df["Vol_30d"] = df["Returns"].rolling(30).std()

    # RSI
    delta = df["Returns"]

    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()

    rs = gain / (loss + 1e-8)

    df["RSI"] = 100 - (100 / (1 + rs))

    # Future 5-day volatility
    df["Target_Vol"] = (
        df["Returns"]
        .rolling(5)
        .std()
        .shift(-5)
    )

    # Historical 10th-percentile return
    historical_threshold = (
        df["Returns"]
        .rolling(252, min_periods=60)
        .quantile(0.10)
    )

    # Minimum return during the next 5 days
    future_returns = pd.concat(
        [
            df["Returns"].shift(-1),
            df["Returns"].shift(-2),
            df["Returns"].shift(-3),
            df["Returns"].shift(-4),
            df["Returns"].shift(-5),
        ],
        axis=1
    )

    future_min_return = future_returns.min(axis=1)


    df["Extreme_Risk_Event"] = (
        future_min_return < historical_threshold
    ).astype(int)

    df.dropna(inplace=True)

    return df