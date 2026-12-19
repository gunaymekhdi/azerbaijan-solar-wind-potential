import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import folium
import joblib
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
from src.features import make_features, add_national_features, split_by_time
from src.evaluate import metrics
from src.locations import LOCATIONS

st.set_page_config(page_title="Azerbaijan Solar & Wind", layout="wide")

CLUSTER_COLORS = ["red", "blue", "green", "purple", "orange"]


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data/processed/all_locations.csv", parse_dates=["date"])
    feats = add_national_features(make_features(df))
    _, _, test = split_by_time(feats)          # 2024: modelin heç vaxt görmədiyi il
    summary = pd.read_csv(ROOT / "data/processed/region_summary.csv", index_col=0)
    clusters = pd.read_csv(ROOT / "data/processed/region_clusters.csv", index_col=0)
    return test, summary, clusters


@st.cache_data
def load_test_results():
    results = pd.read_csv(ROOT / "reports/test_results_2024.csv")
    lstm_path = ROOT / "reports/lstm_test_2024.csv"
    if lstm_path.exists():                     # LSTM nəticəsi varsa, cədvələ əlavə et
        results = pd.concat([results, pd.read_csv(lstm_path)], ignore_index=True)
    return results


@st.cache_resource
def load_models():
    return {n: joblib.load(ROOT / f"models/xgb_{n}.joblib") for n in ("solar", "wind")}


def comparison_table(summary, clusters):
    table = pd.DataFrame({
        "Cluster": clusters["cluster"],
        "Solar CF (%)": summary["solar_cf"] * 100,
        "Solar kWh/kWp/year": summary["solar_kwh_per_kwp_year"],
        "Wind CF (%)": summary["wind_cf"] * 100,
        "Wind speed at 100 m (m/s)": summary["ws_hub_mean"],
        "Wind MWh/turbine/year": summary["wind_mwh_per_turbine_year"],
    })
    table.index.name = "Region"
    return table.round(1)


def cluster_map(table):
    m = folium.Map(location=[40.3, 47.7], zoom_start=7, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri",
        name="Esri Street Map",
    ).add_to(m)
    for name, row in table.iterrows():
        lat, lon = LOCATIONS[name]
        cluster = int(row["Cluster"])
        popup = (
            f"<b>{name}</b><br>"
            f"Solar CF: {row['Solar CF (%)']:.1f}%<br>"
            f"Wind CF: {row['Wind CF (%)']:.1f}%<br>"
            f"Cluster: {cluster}"
        )
        folium.CircleMarker(
            location=[lat, lon],
            radius=8 + row["Wind CF (%)"] * 0.6,   # böyük dairə = daha çox külək
            color=CLUSTER_COLORS[cluster],
            fill=True,
            fill_opacity=0.7,
            popup=folium.Popup(popup, max_width=250),
            tooltip=name,
        ).add_to(m)
    m.fit_bounds([[38.5, 45.0], [41.6, 50.3]])
    return m


test, summary, clusters = load_data()
models = load_models()

st.title("Azerbaijan: Solar & Wind Potential")
st.caption("NASA POWER (~55 km grid). Regional comparison, not for designing a specific plant.")

tab_region, tab_compare, tab_models = st.tabs(
    ["Region forecast", "Compare regions", "Model comparison (2024)"]
)

# ---------------- Tab 1: bir region ----------------
with tab_region:
    region = st.selectbox("Region", sorted(test["location"].unique()))

    st.header(f"{region}: energy potential")
    if region in summary.index:
        st.dataframe(summary.loc[[region]].T.rename(columns={region: "value"}))
    if region in clusters.index:
        st.write(f"Climate cluster: **{int(clusters.loc[region, 'cluster'])}**")

    st.header("Next-day forecast (test year 2024)")
    target = st.radio("Target", ["solar", "wind"], horizontal=True, key="target_region")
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

# ---------------- Tab 2: bütün regionlar ----------------
with tab_compare:
    table = comparison_table(summary, clusters)

    st.header("All regions side by side")
    sort_by = st.selectbox("Sort by", ["Solar CF (%)", "Wind CF (%)"])
    table = table.sort_values(sort_by, ascending=False)
    st.dataframe(table)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Solar capacity factor (%)")
        st.bar_chart(table["Solar CF (%)"], horizontal=True)
    with c2:
        st.subheader("Wind capacity factor (%)")
        st.bar_chart(table["Wind CF (%)"], horizontal=True)

    st.subheader("Climate clusters (KMeans, K=3)")
    st.caption("Color = cluster, circle size = wind CF. Click a circle for details.")
    st_folium(cluster_map(table), height=500, returned_objects=[])

    st.info(
        "The best solar region is not the best wind region. "
        "Wind CF is underestimated because daily mean wind hides windy hours, "
        "so the ranking is more reliable than the absolute values."
    )

# ---------------- Tab 3: modellər ----------------
with tab_models:
    st.header("Next-day forecast accuracy on 2024 (never seen in training)")
    results = load_test_results()
    target_m = st.radio("Target", ["solar", "wind"], horizontal=True, key="target_models")
    res = (results[results["target"] == target_m]
           .drop(columns="target")
           .set_index("model")
           .sort_values("RMSE"))
    res["skill_vs_persistence"] = res["skill_vs_persistence"] * 100
    res = res.rename(columns={"skill_vs_persistence": "Skill vs persistence (%)"})
    st.dataframe(res.round(3))
    st.bar_chart(res["RMSE"], horizontal=True)
    st.caption("Lower RMSE is better. Skill = how much lower the RMSE is than 'tomorrow = today'.")