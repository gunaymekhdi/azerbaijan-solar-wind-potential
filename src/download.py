import time
from pathlib import Path

from src.locations import LOCATIONS
from src.nasa_power import fetch_daily

RAW_DIR = Path("data/raw")
START = "20100101"
END = "20241231"


def download_all():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for name, (lat, lon) in LOCATIONS.items():
        path = RAW_DIR / f"{name}.csv"
        if path.exists():
            print(f"{name}: already downloaded, skip")
            continue

        print(f"{name}: downloading...")
        df = fetch_daily(lat, lon, START, END)
        df.insert(0, "location", name)
        df.insert(1, "lat", lat)
        df.insert(2, "lon", lon)
        df.to_csv(path)
        print(f"{name}: saved {len(df)} rows")
        time.sleep(1)


if __name__ == "__main__":
    download_all()