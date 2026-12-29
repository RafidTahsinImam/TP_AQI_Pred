"""Download PM2.5 from the live stations (OpenAQ) and clean it to daily values.

fetch_hourly() and pm25_to_daily() are shared with the daily run.

Input : OpenAQ API (key in .env), data/interim/pm25_daily.csv (embassy)
Output: data/raw/openaq/<station>.csv (hourly), data/interim/pm25_live_daily.csv
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

SENSORS = {"gulshan": 15403598, "baridhara": 15462183}   # main station first, then the backup
START = pd.Timestamp("2026-02-01", tz="Asia/Dhaka")
MIN_HOURS = 18                                # same rule as the embassy data


def get(url, params, tries=5):
    """Ask OpenAQ, waiting and retrying if it is busy or we are too fast."""
    load_dotenv()
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("No key found in .env")
    for attempt in range(tries):
        r = requests.get(url, params=params, headers={"X-API-Key": key}, timeout=60)
        if r.status_code in (408, 429, 500, 502, 503, 504):
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["results"]
    raise RuntimeError("OpenAQ kept failing. Wait a few minutes and run this again.")


def fetch_hourly(sensor_id, start, end):
    """Hourly PM2.5 between two times, asked for 30 days at a time."""
    rows = []
    while start < end:
        stop = min(start + pd.Timedelta(days=30), end)
        for h in get(f"https://api.openaq.org/v3/sensors/{sensor_id}/hours",
                     {"datetime_from": start.isoformat(), "datetime_to": stop.isoformat(), "limit": 1000}):
            rows.append({"time": h["period"]["datetimeFrom"]["utc"], "pm25": h["value"]})
        start = stop
        time.sleep(1)
    df = pd.DataFrame(rows, columns=["time", "pm25"])
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("Asia/Dhaka").dt.tz_localize(None)
    return df.drop_duplicates("time").sort_values("time")


def pm25_to_daily(hourly):
    """Daily mean, left empty when a day has fewer than MIN_HOURS valid hours."""
    ok = hourly[hourly["pm25"].between(0, 1000)].set_index("time")["pm25"]
    d = ok.resample("D").agg(["mean", "count"])
    return d["mean"].where(d["count"] >= MIN_HOURS).round(1).rename_axis("date")


def main():
    raw = Path("data/raw/openaq")
    raw.mkdir(parents=True, exist_ok=True)
    daily = {}
    for name, sensor_id in SENSORS.items():
        hourly = fetch_hourly(sensor_id, START, pd.Timestamp.now(tz="Asia/Dhaka"))
        hourly.to_csv(raw / f"{name}.csv", index=False)
        daily[name] = pm25_to_daily(hourly)
        print(f"{name:<10}{len(hourly):>7,} hours {daily[name].notna().sum():>5} usable days "
              f"of {len(daily[name])}   {hourly['time'].min()} to {hourly['time'].max()}")
    live = pd.DataFrame(daily).rename_axis("date")
    live.to_csv("data/interim/pm25_live_daily.csv")

    both = live.dropna()
    print(f"\nDays with both stations: {len(both)}")
    print(f"Correlation: {both['baridhara'].corr(both['gulshan']):.2f}")
    print(f"Average gap: {(both['baridhara'] - both['gulshan']).abs().mean():.1f} µg/m³")

    emb = pd.read_csv("data/interim/pm25_daily.csv", parse_dates=["date"]).set_index("date")["pm25"]
    by_month = live.groupby(live.index.month).mean()
    yearly = emb.groupby([emb.index.year, emb.index.month]).mean().unstack()   # one row per year
    by_month["embassy avg"] = yearly.mean()
    by_month["embassy lowest yr"] = yearly.min()
    by_month["embassy highest yr"] = yearly.max()
    print("\nMONTHLY AVERAGE PM2.5: 2026 stations vs embassy 2016-2025")
    print(by_month.round(0).to_string())
    print("\nSaved data/interim/pm25_live_daily.csv")


if __name__ == "__main__":
    main()