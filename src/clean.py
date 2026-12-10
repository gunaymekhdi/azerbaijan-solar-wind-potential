from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/all_locations.csv")

VALID_RANGES = {
    "ALLSKY_SFC_SW_DWN": (0, 12),
    "CLRSKY_SFC_SW_DWN": (0, 12),
    "WS50M": (0, 50),
    "WS10M": (0, 50),
    "T2M": (-50, 60),
    "RH2M": (0, 100),
    "PS": (50, 110),
}
COLUMNS = list(VALID_RANGES)


def load_raw():
    files = sorted(RAW_DIR.glob("*.csv"))
    frames = [pd.read_csv(f, parse_dates=["date"]) for f in files]
    return pd.concat(frames, ignore_index=True)


def missing_report(df):
    return df.groupby("location")[COLUMNS].apply(lambda g: g.isna().mean() * 100).round(2)


def mark_out_of_range(df):
    for col, (low, high) in VALID_RANGES.items():
        bad = (df[col] < low) | (df[col] > high)
        print(f"{col}: {bad.sum()} values out of range [{low}, {high}]")
        df.loc[bad, col] = np.nan
    return df


def fill_short_gaps(df, limit=3):
    df = df.sort_values(["location", "date"]).reset_index(drop=True)
    df[COLUMNS] = df.groupby("location")[COLUMNS].transform(
        lambda s: s.interpolate(limit=limit, limit_area="inside")
    )
    return df


def main():
    df = load_raw()
    print("Raw shape:", df.shape)
    print("\nMissing % per location before cleaning:")
    print(missing_report(df))

    print()
    df = mark_out_of_range(df)
    df = fill_short_gaps(df)

    print("\nMissing % per location after cleaning:")
    print(missing_report(df))

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print("\nSaved:", PROCESSED_PATH, df.shape)
    print(df[COLUMNS].describe().round(2))


if __name__ == "__main__":
    main()