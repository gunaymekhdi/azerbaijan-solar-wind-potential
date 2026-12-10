import time

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
DEFAULT_PARAMETERS = ("ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN",
                      "WS50M", "WS10M", "T2M", "RH2M", "PS")
MISSING_VALUE = -999
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def fetch_daily(lat, lon, start, end, parameters=DEFAULT_PARAMETERS,
                community="RE", timeout=60, retries=3):
    params = {
        "parameters": ",".join(parameters),
        "community": community,
        "latitude": lat,
        "longitude": lon,
        "start": start,
        "end": end,
        "format": "JSON",
    }

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(BASE_URL, params=params, timeout=timeout)
        except requests.RequestException as error:
            problem = f"network error: {error}"
        else:
            if response.status_code == 200:
                data = response.json()
                break
            if response.status_code not in RETRYABLE_STATUS:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:300]}")
            problem = f"HTTP {response.status_code}"

        print(f"Attempt {attempt}/{retries} failed: {problem}")
        if attempt == retries:
            raise RuntimeError(f"All {retries} attempts failed: {problem}")
        time.sleep(5 * attempt)

    df = pd.DataFrame(data["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(MISSING_VALUE, np.nan)
    return df