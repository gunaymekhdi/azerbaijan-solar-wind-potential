"""Helpers for downloading daily data from the NASA POWER API."""

import time

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
DEFAULT_PARAMETERS = ["ALLSKY_SFC_SW_DWN", "WS50M", "T2M"]
MISSING_VALUE = -999


def fetch_daily(lat, lon, start, end, parameters=DEFAULT_PARAMETERS,
                community="RE", timeout=60, retries=3):
    """Download daily data for one point and return a clean DataFrame.

    start and end are strings in YYYYMMDD format.
    Missing values (-999) are converted to NaN.
    """
    params = {
        "parameters": ",".join(parameters),
        "community": community,
        "latitude": lat,
        "longitude": lon,
        "start": start,
        "end": end,
        "format": "JSON",
    }

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(BASE_URL, params=params, timeout=timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            data = response.json()
            break
        except (requests.RequestException, RuntimeError) as error:
            last_error = error
            print(f"Attempt {attempt}/{retries} failed: {error}")
            time.sleep(5)
    else:
        raise RuntimeError(f"All {retries} attempts failed. Last error: {last_error}")

    df = pd.DataFrame(data["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(MISSING_VALUE, np.nan)
    return df