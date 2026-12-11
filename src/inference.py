import joblib

from src.features import engineer_features


VOL_MODEL_PATH = "artifacts/vol_model.joblib"
RISK_MODEL_PATH = "artifacts/tail_risk_model.joblib"
FEATURES_PATH = "artifacts/feature_cols.joblib"


def load_models():
    vol_model = joblib.load(
        VOL_MODEL_PATH
    )

    risk_model = joblib.load(
        RISK_MODEL_PATH
    )

    feature_cols = joblib.load(
        FEATURES_PATH
    )

    return (
        vol_model,
        risk_model,
        feature_cols
    )


def predict_risk(raw_data):
    vol_model, risk_model, feature_cols = load_models()

    features = engineer_features(raw_data)

    if features.empty:
        raise ValueError(
            "Not enough data to create features."
        )

    latest = features.iloc[[-1]]

    X = latest[feature_cols]

    predicted_volatility = vol_model.predict(X)[0]

    risk_probability = risk_model.predict_proba(X)[0, 1]

    return {
        "predicted_volatility": predicted_volatility,
        "risk_probability": risk_probability,
    }