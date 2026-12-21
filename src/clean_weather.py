"""Turn hourly Open-Meteo weather into one row per day.

Input : data/raw/weather_hourly.csv
Output: data/interim/weather_daily.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

df = pd.read_csv("data/raw/weather_hourly.csv", parse_dates=["time"]).set_index("time")
print("Hourly rows:", len(df), "| missing values:", int(df.isna().sum().sum()))

# Wind direction is an angle: turn it into x/y parts before averaging
rad = np.deg2rad(df["wind_direction_10m"])
df["wind_sin"] = np.sin(rad)
df["wind_cos"] = np.cos(rad)

daily = df.resample("D").agg({
    "temperature_2m": "mean",
    "relative_humidity_2m": "mean",
    "precipitation": "sum",        # rain adds up over the day
    "wind_speed_10m": "mean",
    "wind_sin": "mean",
    "wind_cos": "mean",
    "surface_pressure": "mean",
})
daily.columns = ["temp", "humidity", "rain", "wind_speed", "wind_sin", "wind_cos", "pressure"]
daily.index.name = "date"

Path("data/interim").mkdir(parents=True, exist_ok=True)
daily.round(2).to_csv("data/interim/weather_daily.csv")
print("Daily rows:", len(daily), "|", daily.index.min().date(), "to", daily.index.max().date())
print(daily.describe().round(1))