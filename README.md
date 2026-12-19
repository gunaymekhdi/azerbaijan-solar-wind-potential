# Azerbaijan Solar and Wind Energy Potential: Analysis and Forecasting

Open NASA POWER data is used to estimate how much solar and wind energy different regions of Azerbaijan could produce, to group regions into climate profiles, and to forecast next-day solar radiation and wind speed with machine learning, compared honestly against simple baselines.

**Live demo:** https://az-solar-wind.streamlit.app

## Main findings

- **Solar and wind favour different regions.** Nakhchivan has the best solar capacity factor (about 15.4%), while Absheron has the best wind capacity factor (about 25%). The best solar region is among the worst for wind.
- **Three climate clusters** (KMeans, K=3, silhouette 0.352): a coastal and lowland group (wind-rich), a highland group (Ganja, Lachin) and a hot, dry, solar-rich but wind-poor group (Fuzuli, Nakhchivan).
- **Machine learning helps, but only a little.** On the untouched 2024 test year, XGBoost beats the "tomorrow equals today" baseline by about 15% in RMSE, but it is **not better than plain linear regression for solar** and only about 1% better for wind. Extensive tuning and extra features changed results by less than 1%.

## Data

- Source: [NASA POWER](https://power.larc.nasa.gov/) daily data, 2010 to 2024 (5,479 days per region).
- Variables: solar radiation (`ALLSKY_SFC_SW_DWN`), wind speed at 50 m (`WS50M`), temperature (`T2M`), humidity (`RH2M`), pressure (`PS`).
- 13 regions: Absheron, Alat, Ganja, Guba, Fuzuli, Lachin, Lankaran, Mingachevir, Nakhchivan, Shamakhi, Sheki, Shirvan, Sumgait (71,227 rows after cleaning).
- Cleaning: NASA's `-999` fill value becomes missing, then values are range-checked. No missing or out-of-range values remained.

## Project structure

```
src/         reusable code (download, clean, features, energy, clustering, evaluate)
notebooks/   step-by-step analysis (01 NASA test ... 08 tuning)
app/         Streamlit demo
reports/     result tables, figures, SHAP plots, interactive map
models/      saved XGBoost models (2 final models committed for the app)
data/        raw data (not committed) and processed CSVs (app files committed)
```

## Methods

### 1. Energy potential (`src/energy.py`, notebook 03)
- **Solar:** energy per kWp from daily radiation with performance ratio 0.80.
- **Wind:** wind speed is moved from 50 m to 100 m hub height using a shear exponent estimated per region from 10 m and 50 m wind. Power comes from a 3 MW turbine curve (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s), corrected for air density, with a 0.90 loss factor.
- Capacity factor is used to compare regions.

![Capacity factors](reports/figures/capacity_factors.png)

### 2. Regional clustering (`src/clustering.py`, notebook 04)
KMeans on seven standardized region features: solar CF, wind CF, mean temperature, humidity, pressure, solar seasonality and wind variability. K=3 had the best silhouette score (0.352).

| Cluster | Regions | Profile |
|---|---|---|
| 0 | Absheron, Alat, Guba, Lankaran, Mingachevir, Shamakhi, Sheki, Shirvan, Sumgait | Warm lowland and coast, best wind (CF 13%) |
| 1 | Ganja, Lachin | Cooler highland, low wind (CF 5.8%) |
| 2 | Fuzuli, Nakhchivan | Driest, best solar (CF 14.8%), weakest wind (CF 4.2%) |

![Cluster map](reports/figures/map.png)

### 3. Forecasting (`src/features.py`, `src/evaluate.py`, notebooks 05 to 08)
Task: predict **next-day** solar radiation and wind speed for each region.

- **Features (24, plus 3 national means):** lags (1, 2, 3, 7 days), rolling means (3, 7, 14 days), clear-sky index, day-of-year sine and cosine, temperature and pressure changes. National daily means of radiation, wind and pressure change are added in the final version.
- **Time-based split, no shuffling:** train up to 2021, validation 2022 to 2023, **test 2024 (opened only once)**. Hyperparameters were tuned with `TimeSeriesSplit` on the training years only.
- **Models:** persistence, seasonal average, linear regression, Random Forest, XGBoost.

## Results (test year 2024, RMSE)

| Target | Persistence | Seasonal | Linear | XGBoost (tuned) | XGBoost skill vs persistence |
|---|---|---|---|---|---|
| Solar (kWh/m²/day) | 1.286 | 1.318 | **1.095** | 1.098 | 14.6% |
| Wind (m/s) | 1.904 | 1.912 | 1.625 | **1.611** | 15.4% |

What this means:
- ML models beat persistence by about 15% on a year they never saw, so the gain is real.
- XGBoost is practically equal to linear regression. The extra complexity is not justified by accuracy alone.
- The seasonal average is worse than persistence: daily weather varies far more than the climatology.
- Wind R² is only about 0.40, so most day-to-day wind variation is not predictable from this data.
- XGBoost forecasts are smooth and underestimate extreme gusts.
- Tuning gain was under 1%. National-mean features gave a marginal gain (validation RMSE solar 1.034 to 1.029, wind 1.686 to 1.670).

### Explainability (SHAP)
The model mostly uses the season, today's value and recent averages, which is physically sensible and shows no hidden structure. For solar the top features are `doy_cos`, the national mean radiation and today's radiation. For wind they are today's wind, the 14-day mean wind, pressure and temperature. SHAP shows what the model relies on, not causes.

![SHAP solar](reports/shap_solar.png)
![SHAP wind](reports/shap_wind.png)

## Demo app

A Streamlit app lets you pick a region and see its energy potential, climate cluster and the 2024 next-day forecast against reality and the persistence baseline.

The app is deployed on Streamlit Community Cloud: https://az-solar-wind.streamlit.app (it may take ~30 seconds to wake up after a period of inactivity).

![App screenshot](reports/figures/app_screenshot.png)

## How to run

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt

python -m src.download      # NASA POWER download
python -m src.clean         # cleaning, writes data/processed/all_locations.csv
# run notebooks 03 to 08 in order (creates region tables and models/xgb_*.joblib)

python -m streamlit run app/streamlit_app.py
```

Raw data is not committed. The processed CSVs and the two XGBoost models are committed so the online app can run; they can also be regenerated from the steps above.

## Limitations

- **Resolution and source.** NASA POWER is satellite and model data at roughly 55 km resolution, not ground-station measurements. It is suitable for **regional comparison, not for designing a specific power plant**.
- **Shared grid cells.** Some regions fall into the same NASA grid cell. Gobustan and Shamakhi were identical, so Gobustan was dropped. Sheki and Mingachevir share the same wind and temperature cell. Their differences are therefore not independent evidence.
- **Energy assumptions.** Results depend on the stated performance ratio (0.80), the 3 MW turbine curve, 100 m hub height, the loss factor (0.90) and the shear estimate.
- **Daily averages understate wind energy.** Wind power grows with the cube of speed, so daily mean wind speed hides the high-speed hours. Wind capacity factors are therefore underestimated, and the ranking is more reliable than the absolute values.
- **Few regions for clustering.** With 13 points, cluster results are descriptive and sensitive to the choice of features.
- **Forecast ceiling.** Gains over simple baselines are modest and the models cannot catch extreme events. Only one weather data source is used, with no external forecasts or ground observations.
- **Single test year.** The test result comes from 2024 only, a different year could rank models differently.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Folium, Matplotlib, Seaborn, Streamlit, joblib.