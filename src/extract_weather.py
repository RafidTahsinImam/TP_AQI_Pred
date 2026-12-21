import requests
import pandas as pd
from pathlib import Path

URL = "https://archive-api.open-meteo.com/v1/archive"
OUT = Path("data/raw/weather_hourly.csv")

params = {
    "latitude": 23.80,
    "longitude": 90.42,
    "start_date": "2016-01-01",
    "end_date": "2026-12-15",
    "hourly": ",".join([
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_direction_10m",
        "surface_pressure",
    ]),
    "timezone": "Asia/Dhaka",
}

print("Requesting weather data...")
r = requests.get(URL, params=params, timeout=300)
r.raise_for_status()

df = pd.DataFrame(r.json()["hourly"])
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)

print(f"Saved {len(df):,} rows to {OUT}")
print(df.head())
print(df.isna().sum())