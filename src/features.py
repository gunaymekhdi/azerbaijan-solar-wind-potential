import numpy as np
import pandas as pd

LAG_DAYS = (1, 2, 3, 7)
ROLL_WINDOWS = (3, 7, 14)
BASE_COLUMNS = ["ALLSKY_SFC_SW_DWN", "WS50M", "T2M", "RH2M", "PS"]
LAGGED_COLUMNS = ("ALLSKY_SFC_SW_DWN", "WS50M")
NON_FEATURES = ["date", "location", "target_solar", "target_wind", "target_doy"]


def make_features(df):
    df = df.sort_values(["location", "date"]).reset_index(drop=True)
    g = df.groupby("location")

    feats = pd.DataFrame({"date": df["date"], "location": df["location"]})
    for col in BASE_COLUMNS:
        feats[col] = df[col]

    feats["clear_sky_index"] = df["ALLSKY_SFC_SW_DWN"] / df["CLRSKY_SFC_SW_DWN"]

    for col in LAGGED_COLUMNS:
        for lag in LAG_DAYS:
            feats[f"{col}_lag{lag}"] = g[col].shift(lag)
        for window in ROLL_WINDOWS:
            feats[f"{col}_roll{window}"] = g[col].transform(
                lambda s, w=window: s.rolling(w).mean()
            )

    feats["T2M_diff1"] = g["T2M"].diff()
    feats["PS_diff1"] = g["PS"].diff()

    doy = df["date"].dt.dayofyear
    feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    feats["target_solar"] = g["ALLSKY_SFC_SW_DWN"].shift(-1)
    feats["target_wind"] = g["WS50M"].shift(-1)
    feats["target_doy"] = (df["date"] + pd.Timedelta(days=1)).dt.dayofyear

    return feats.dropna().reset_index(drop=True)


def split_by_time(feats):
    year = feats["date"].dt.year
    train = feats[year <= 2021]
    val = feats[(year >= 2022) & (year <= 2023)]
    test = feats[year == 2024]
    return train, val, test


def feature_columns(feats):
    return [c for c in feats.columns if c not in NON_FEATURES]



def add_national_features(feats):
    feats = feats.copy()
    for col in ("ALLSKY_SFC_SW_DWN", "WS50M", "PS_diff1"):
        feats[f"{col}_nat_mean"] = feats.groupby("date")[col].transform("mean")
    return feats