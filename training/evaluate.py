import os
import sys

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

sys.path.append(
    os.path.dirname(os.path.dirname(__file__))
)

from src.features import FEATURE_COLS


TEST_FILE = "artifacts/test_data.csv"


if __name__ == "__main__":
    test_data = pd.read_csv(
        TEST_FILE,
        index_col=0
    )

    vol_model = joblib.load(
        "artifacts/vol_model.joblib"
    )

    risk_model = joblib.load(
        "artifacts/tail_risk_model.joblib"
    )

    X_test = test_data[FEATURE_COLS]

    y_vol = test_data["Target_Vol"]
    y_risk = test_data["Extreme_Risk_Event"]

    vol_predictions = vol_model.predict(
        X_test
    )

    rmse = mean_squared_error(
        y_vol,
        vol_predictions
    ) ** 0.5

    mae = mean_absolute_error(
        y_vol,
        vol_predictions
    )

    risk_predictions = risk_model.predict(
        X_test
    )

    risk_probabilities = risk_model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_risk,
        risk_predictions
    )

    roc_auc = roc_auc_score(
        y_risk,
        risk_probabilities
    )

    print("\nModel Evaluation")
    print("----------------")

    print(f"Volatility RMSE: {rmse:.6f}")
    print(f"Volatility MAE:  {mae:.6f}")
    print(f"Risk Accuracy:   {accuracy:.4f}")
    print(f"Risk ROC-AUC:    {roc_auc:.4f}")