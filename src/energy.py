import numpy as np
import pandas as pd

PERFORMANCE_RATIO = 0.80
LOW_HEIGHT = 10
MEASURE_HEIGHT = 50
HUB_HEIGHT = 100
CUT_IN = 3.0
RATED_SPEED = 12.0
CUT_OUT = 25.0
RATED_POWER_KW = 3000
AIR_DENSITY_STD = 1.225
GAS_CONSTANT = 287.05
WIND_LOSS_FACTOR = 0.90


def solar_kwh_per_kwp(ghi, pr=PERFORMANCE_RATIO):
    return ghi * pr


def wind_shear_exponent(ws10, ws50):
    return np.log(ws50 / ws10) / np.log(MEASURE_HEIGHT / LOW_HEIGHT)


def speed_at_hub(ws50, alpha, hub=HUB_HEIGHT):
    return ws50 * (hub / MEASURE_HEIGHT) ** alpha


def air_density(pressure_kpa, temp_c):
    return pressure_kpa * 1000 / (GAS_CONSTANT * (temp_c + 273.15))


def turbine_power_kw(speed, density=AIR_DENSITY_STD):
    v = np.asarray(speed, dtype=float)
    rho = np.asarray(density, dtype=float)
    ramp = (v**3 - CUT_IN**3) / (RATED_SPEED**3 - CUT_IN**3)
    power = np.where(
        v < CUT_IN, 0.0,
        np.where(v < RATED_SPEED, RATED_POWER_KW * ramp,
                 np.where(v <= CUT_OUT, RATED_POWER_KW, 0.0)),
    )
    return np.minimum(power * rho / AIR_DENSITY_STD, RATED_POWER_KW)


def add_energy(df):
    df = df.copy()
    alpha = wind_shear_exponent(
        df.groupby("location")["WS10M"].mean(),
        df.groupby("location")["WS50M"].mean(),
    )
    df["shear_alpha"] = df["location"].map(alpha)
    df["ws_hub"] = speed_at_hub(df["WS50M"], df["shear_alpha"])
    df["air_density"] = air_density(df["PS"], df["T2M"])
    df["solar_kwh_per_kwp"] = solar_kwh_per_kwp(df["ALLSKY_SFC_SW_DWN"])
    df["wind_kwh_per_turbine"] = (
        turbine_power_kw(df["ws_hub"], df["air_density"]) * 24 * WIND_LOSS_FACTOR
    )
    return df


def summarize(df):
    g = df.groupby("location")
    summary = pd.DataFrame({
        "solar_kwh_per_kwp_year": g["solar_kwh_per_kwp"].mean() * 365,
        "solar_cf": g["solar_kwh_per_kwp"].mean() / 24,
        "ws_hub_mean": g["ws_hub"].mean(),
        "wind_mwh_per_turbine_year": g["wind_kwh_per_turbine"].mean() * 365 / 1000,
        "wind_cf": g["wind_kwh_per_turbine"].mean() / (RATED_POWER_KW * 24),
        "shear_alpha": g["shear_alpha"].first(),
    })
    return summary.round(3).sort_values("wind_cf", ascending=False)