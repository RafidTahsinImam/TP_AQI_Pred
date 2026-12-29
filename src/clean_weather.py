"""Turn hourly Open-Meteo weather into one row per day.

weather_to_daily() is shared by the training pipeline and the daily run.

Input : data/raw/weather_hourly.csv
Output: data/interim/weather_daily.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd


def weather_to_daily(hourly):
    """hourly: Open-Meteo columns, indexed by local time. Returns one row per day."""
    df = hourly.copy()
    rad = np.deg2rad(df["wind_direction_10m"])        # direction is an angle: split into x/y parts
    df["wind_sin"], df["wind_cos"] = np.sin(rad), np.cos(rad)
    daily = df.resample("D").agg({
        "temperature_2m": "mean",
        "relative_humidity_2m": "mean",
        "precipitation": "sum",                       # rain adds up over the day
        "wind_speed_10m": "mean",
        "wind_sin": "mean",
        "wind_cos": "mean",
        "surface_pressure": "mean",
    })
    daily.columns = ["temp", "humidity", "rain", "wind_speed", "wind_sin", "wind_cos", "pressure"]
    daily.index.name = "date"
    return daily.round(2)


def main():
    hourly = pd.read_csv("data/raw/weather_hourly.csv", parse_dates=["time"]).set_index("time")
    print("Hourly rows:", len(hourly), "| missing values:", int(hourly.isna().sum().sum()))
    daily = weather_to_daily(hourly)
    Path("data/interim").mkdir(parents=True, exist_ok=True)
    daily.to_csv("data/interim/weather_daily.csv")
    print("Daily rows:", len(daily), "|", daily.index.min().date(), "to", daily.index.max().date())


if __name__ == "__main__":
    main()