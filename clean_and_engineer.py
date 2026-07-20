"""
Federal Contract Watchdog — Step 1: Clean & Engineer Features

Turns the raw USAspending.gov contract export into a clean, model-ready
feature table. Run this once before train_model.py.

Input:  data/full_contracts.csv
Output: data/features.csv
"""
import pandas as pd

INPUT_PATH = "data/full_contracts.csv"
OUTPUT_PATH = "data/features.csv"


def main():
    # ---- 1. Load -----------------------------------------------------
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} raw rows")

    # ---- 2. Basic cleaning --------------------------------------------
    df = df.drop_duplicates()

    # Separate out de-obligations/modifications (zero or negative amount) —
    # these aren't "new spending", so they don't belong in the anomaly model
    mods = df[df["Award Amount"] <= 0].copy()
    df = df[df["Award Amount"] > 0].copy()
    print(f"Set aside {len(mods)} modification/de-obligation rows (amount <= 0)")

    # Drop rows missing fields we absolutely need
    required = ["Award Amount", "NAICS: code", "Awarding Agency", "Recipient Name"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"Dropped {before - len(df)} rows missing required fields")
    print(f"{len(df)} rows remain for analysis")

    if len(df) == 0:
        raise SystemExit("No rows left after cleaning — check your input CSV.")

    # ---- 3. Feature engineering -----------------------------------------
    # Peer group = same agency + same NAICS industry code.
    # Comparing a $5K office-supply contract to a $5M construction contract
    # directly would be meaningless — this fixes that.
    df["NAICS: code"] = df["NAICS: code"].astype(str)
    df["peer_group"] = df["Awarding Agency"] + " | " + df["NAICS: code"]

    peer_median = df.groupby("peer_group")["Award Amount"].transform("median")
    df["price_vs_peer_median"] = df["Award Amount"] / peer_median

    # Vendor concentration: how much of THIS agency's total spend goes to
    # THIS vendor
    agency_totals = df.groupby("Awarding Agency")["Award Amount"].transform("sum")
    vendor_agency_totals = df.groupby(["Awarding Agency", "Recipient Name"])[
        "Award Amount"
    ].transform("sum")
    df["vendor_share_of_agency"] = vendor_agency_totals / agency_totals

    # Contract duration in days (bonus feature)
    df["Start Date"] = pd.to_datetime(df["Start Date"], errors="coerce")
    df["End Date"] = pd.to_datetime(df["End Date"], errors="coerce")
    df["duration_days"] = (df["End Date"] - df["Start Date"]).dt.days
    median_duration = df["duration_days"].median()
    df["duration_days"] = df["duration_days"].fillna(median_duration)
    df.loc[df["duration_days"] < 0, "duration_days"] = median_duration

    # How many other contracts exist in this same peer group (tiny peer
    # groups make "median" comparisons shaky — worth knowing which are thin)
    df["peer_group_size"] = df.groupby("peer_group")["peer_group"].transform("count")

    # ---- 4. Save ----------------------------------------------------------
    keep_cols = [
        "Award ID",
        "Recipient Name",
        "Awarding Agency",
        "Awarding Sub Agency",
        "NAICS: code",
        "NAICS: description",
        "PSC: description",
        "Award Amount",
        "price_vs_peer_median",
        "vendor_share_of_agency",
        "duration_days",
        "peer_group",
        "peer_group_size",
        "Description",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df_out = df[keep_cols].copy()
    df_out.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved {len(df_out)} rows with engineered features to {OUTPUT_PATH}")
    print(
        df_out[
            ["Award Amount", "price_vs_peer_median", "vendor_share_of_agency", "duration_days"]
        ].describe()
    )


if __name__ == "__main__":
    main()
