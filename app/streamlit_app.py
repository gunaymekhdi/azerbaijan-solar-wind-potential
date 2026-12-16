import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st
from src.features import make_features, add_national_features, split_by_time
from src.evaluate import metrics
from src.locations import LOCATIONS

st.set_page_config(page_title="Azerbaijan Solar & Wind", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data/processed/all_locations.csv", parse_dates=["date"])
    feats = add_national_features(make_features(df))
    _, _, test = split_by_time(feats)          # 2024: modelin heç vaxt görmədiyi il
    summary = pd.read_csv(ROOT / "data/processed/region_summary.csv", index_col=0)
    clusters = pd.read_csv(ROOT / "data/processed/region_clusters.csv", index_col=0)
    return test, summary, clusters

@st.cache_resource
def load_models():
    return {n: joblib.load(ROOT / f"models/xgb_{n}.joblib") for n in ("solar", "wind")}

test, summary, clusters = load_data()
models = load_models()

st.title("Azerbaijan: Solar & Wind Potential")
st.caption("NASA POWER (~55 km grid). Regional comparison, not for designing a specific plant.")

region = st.sidebar.selectbox("Region", sorted(test["location"].unique()))

# 1) Energy potential
st.header(f"{region}: energy potential")
if region in summary.index:
    st.dataframe(summary.loc[[region]].T.rename(columns={region: "value"}))
if region in clusters.index:
    st.write(f"Climate cluster: **{int(clusters.loc[region, 'cluster'])}**")

# 2) Forecast vs reality on 2024
st.header("Next-day forecast (test year 2024)")
target = st.radio("Target", ["solar", "wind"], horizontal=True)
tcol = f"target_{target}"
today_col = "ALLSKY_SFC_SW_DWN" if target == "solar" else "WS50M"
unit = "kWh/m²/day" if target == "solar" else "m/s"

m = models[target]
r = test[test["location"] == region].sort_values("date").set_index("date")
chart = pd.DataFrame({
    "Actual (next day)": r[tcol],
    "XGBoost forecast": m["model"].predict(r[m["cols"]]),
    "Persistence (tomorrow = today)": r[today_col],
})
st.line_chart(chart)
st.caption(f"Unit: {unit}")

c1, c2 = st.columns(2)
c1.metric("XGBoost RMSE", round(metrics(r[tcol], chart["XGBoost forecast"])["RMSE"], 3))
c2.metric("Persistence RMSE", round(metrics(r[tcol], chart["Persistence (tomorrow = today)"])["RMSE"], 3))