import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "solar_cf",
    "wind_cf",
    "temp_mean",
    "humidity_mean",
    "pressure_mean",
    "solar_seasonality",
    "wind_variability",
]


def build_features(df, summary):
    month = df["date"].dt.month
    monthly_solar = df.groupby(["location", month])["ALLSKY_SFC_SW_DWN"].mean().unstack()
    g = df.groupby("location")
    features = pd.DataFrame({
        "solar_cf": summary["solar_cf"],
        "wind_cf": summary["wind_cf"],
        "temp_mean": g["T2M"].mean(),
        "humidity_mean": g["RH2M"].mean(),
        "pressure_mean": g["PS"].mean(),
        "solar_seasonality": monthly_solar.max(axis=1) - monthly_solar.min(axis=1),
        "wind_variability": g["WS50M"].std() / g["WS50M"].mean(),
    })
    return features[FEATURE_COLUMNS]


def scale(features):
    return StandardScaler().fit_transform(features)


def evaluate_k(X, k_values=range(2, 6)):
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({
            "k": k,
            "inertia": round(model.inertia_, 2),
            "silhouette": round(silhouette_score(X, model.labels_), 3),
        })
    return pd.DataFrame(rows)


def fit_clusters(X, k):
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)