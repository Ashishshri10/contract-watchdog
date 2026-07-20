"""
Federal Contract Watchdog — Step 2: Train the Anomaly Detection Model

Trains an Isolation Forest on the engineered features and saves it,
along with a scored version of the full dataset for the Streamlit app.

Input:  data/features.csv
Output: model.joblib, data/scored_contracts.csv
"""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

INPUT_PATH = "data/features.csv"
SCORED_OUTPUT_PATH = "data/scored_contracts.csv"
MODEL_OUTPUT_PATH = "model.joblib"

FEATURE_COLS = ["price_vs_peer_median", "vendor_share_of_agency", "duration_days"]
CONTAMINATION = 0.03  # expected proportion of outliers — tune if needed


def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} rows from {INPUT_PATH}")

    X = df[FEATURE_COLS].copy()
    for col in FEATURE_COLS:
        X[col] = X[col].fillna(X[col].median())

    # Scale features so no single one dominates just because of its numeric range
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=CONTAMINATION, random_state=42, n_estimators=200
    )
    model.fit(X_scaled)

    # decision_function: higher = more normal, lower = more anomalous
    df["anomaly_score"] = model.decision_function(X_scaled)
    df["is_outlier"] = model.predict(X_scaled) == -1  # -1 means flagged

    n_flagged = int(df["is_outlier"].sum())
    print(f"Flagged {n_flagged} outliers out of {len(df)} contracts")

    print("\nTop 10 most anomalous contracts:")
    display_cols = [
        c
        for c in [
            "Recipient Name",
            "Awarding Agency",
            "Award Amount",
            "price_vs_peer_median",
            "anomaly_score",
        ]
        if c in df.columns
    ]
    print(df.sort_values("anomaly_score").head(10)[display_cols].to_string(index=False))

    # Save everything the Streamlit app will need
    joblib.dump(
        {"model": model, "scaler": scaler, "feature_cols": FEATURE_COLS},
        MODEL_OUTPUT_PATH,
    )
    df.to_csv(SCORED_OUTPUT_PATH, index=False)
    print(f"\nSaved {MODEL_OUTPUT_PATH} and {SCORED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
