"""The daily run: fetch new data, forecast tomorrow, and check past forecasts.

Run it once every evening, at 9 pm or later:   python src/run_daily.py

Writes to data/aqi.db:
  pm25_live     one row per day and station
  weather_live  recent daily weather
  predictions   one row per forecast; the actual value is filled in later
"""
import json
import sqlite3
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
import requests

from aqi import pm25_to_aqi
from clean_weather import weather_to_daily
from extract_live import SENSORS, fetch_hourly, pm25_to_daily
from features import WEATHER, build_features

DB = "data/aqi.db"
MODEL = Path("models/live_model.joblib")
NEED = ["pm25_next", "pm25_lag0", "pm25_mean7"]
DAY = pd.Timedelta(days=1)


def setup(con):
    con.executescript("""
    CREATE TABLE IF NOT EXISTS pm25_live (date TEXT, station TEXT, pm25 REAL, PRIMARY KEY (date, station));
    CREATE TABLE IF NOT EXISTS weather_live (date TEXT PRIMARY KEY, temp REAL, humidity REAL, rain REAL,
        wind_speed REAL, wind_sin REAL, wind_cos REAL, pressure REAL);
    CREATE TABLE IF NOT EXISTS predictions (target_date TEXT PRIMARY KEY, made_at TEXT, station TEXT,
        pm25_today REAL, pm25_pred REAL, aqi INTEGER, category TEXT, reasons TEXT,
        model_version TEXT, actual REAL);
    """)
    if con.execute("SELECT COUNT(*) FROM pm25_live").fetchone()[0] == 0:      # first run: load history
        old = pd.read_csv("data/interim/pm25_live_daily.csv").melt("date", var_name="station", value_name="pm25")
        save_pm25(con, old.dropna())


def save_pm25(con, df):
    con.executemany("INSERT OR REPLACE INTO pm25_live VALUES (?, ?, ?)",
                    df[["date", "station", "pm25"]].values.tolist())


# ---------- 1. New PM2.5: refetch from the last saved day, so gaps repair themselves ----------
def update_pm25(con, now):
    for station, sensor_id in SENSORS.items():
        last = con.execute("SELECT MAX(date) FROM pm25_live WHERE station = ?", (station,)).fetchone()[0]
        start = min(pd.Timestamp(last or "2026-02-01"), now.tz_localize(None).normalize()) - 7 * DAY
        try:
            daily = pm25_to_daily(fetch_hourly(sensor_id, start.tz_localize("Asia/Dhaka"), now)).dropna()
        except (requests.RequestException, RuntimeError) as e:
            print(f"  {station}: could not download ({type(e).__name__})")
            continue
        save_pm25(con, pd.DataFrame({"date": daily.index.strftime("%Y-%m-%d"), "station": station,
                                     "pm25": daily.values}))
        print(f"  {station}: latest usable day {daily.index.max().date() if len(daily) else 'none'}")


# ---------- 2. Weather: the past 92 days, today, and tomorrow's forecast ----------
def update_weather(con, today):
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
        "latitude": 23.80, "longitude": 90.42, "timezone": "Asia/Dhaka", "past_days": 92, "forecast_days": 2,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
                  "wind_direction_10m,surface_pressure"})
    r.raise_for_status()
    hourly = pd.DataFrame(r.json()["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    recent = weather_to_daily(hourly.set_index("time")).dropna()
    past = recent.loc[:today].reset_index()                       # the forecast itself is not stored
    past["date"] = past["date"].dt.strftime("%Y-%m-%d")
    con.executemany("INSERT OR REPLACE INTO weather_live VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    past[["date"] + WEATHER].values.tolist())
    stored = pd.read_sql("SELECT * FROM weather_live", con, parse_dates=["date"]).set_index("date")
    archive = pd.read_csv("data/interim/weather_daily.csv", parse_dates=["date"]).set_index("date")
    return archive.combine_first(stored).combine_first(recent)


def features_for(con, station, weather, hol):
    pm = pd.read_sql("SELECT date, pm25 FROM pm25_live WHERE station = ?", con,
                     params=(station,), parse_dates=["date"]).set_index("date")["pm25"]
    return build_features(weather.join(pm), hol).loc["2026-01-01":]


# ---------- 3. Model: retrained automatically at the start of each month ----------
def get_model(con, weather, hol, today):
    version = today.strftime("%Y-%m")
    if MODEL.exists():
        saved = joblib.load(MODEL)
        if saved["version"] == version:
            return saved
    base = joblib.load("models/lgbm_pm25.joblib")                 # same settings and inputs as Phase 6
    embassy = pd.read_csv("data/interim/features.csv", parse_dates=["date"]).set_index("date").dropna(subset=NEED)
    live = features_for(con, "gulshan", weather, hol).loc[:today - 2 * DAY].dropna(subset=NEED)
    data = pd.concat([embassy, live])
    model = lgb.LGBMRegressor(**base["model"].get_params()).fit(data[base["features"]], data["pm25_next"])
    saved = {"model": model, "features": base["features"], "version": version}
    joblib.dump(saved, MODEL)
    print(f"  retrained on {len(embassy):,} embassy days + {len(live):,} Gulshan days")
    return saved


# ---------- 4. Forecast tomorrow, using the backup station if the main one has a gap ----------
def forecast(con, weather, hol, now, today):
    saved = get_model(con, weather, hol, today)
    tomorrow = today + DAY
    if tomorrow not in weather.index:
        print("No forecast made: tomorrow's weather is missing.")
        return
    for station in SENSORS:
        row = features_for(con, station, weather, hol).loc[[today]]
        if row["pm25_lag0"].notna().all():
            break
    else:
        print("No forecast made: neither station has 18 valid hours for today yet. Try again later tonight.")
        return
    X = row[saved["features"]].astype(float)
    pred = max(float(saved["model"].predict(X)[0]), 0.0)
    push = pd.Series(saved["model"].predict(X, pred_contrib=True)[0][:-1], index=saved["features"])   # SHAP
    top = push.loc[push.abs().sort_values(ascending=False).index[:6]].round(1).to_dict()
    aqi, category = pm25_to_aqi(pred)
    con.execute("INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (tomorrow.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d %H:%M"), station,
                 float(row["pm25_lag0"].iloc[0]), round(pred, 1), aqi, category, json.dumps(top), saved["version"]))
    print(f"\nFORECAST FOR {tomorrow:%A %d %B %Y} (using {station})")
    print(f"  PM2.5 today so far : {row['pm25_lag0'].iloc[0]:.0f} µg/m³")
    print(f"  PM2.5 tomorrow     : {pred:.0f} µg/m³")
    print(f"  AQI                : {aqi}, {category}")
    print("  Biggest pushes     : " + ", ".join(f"{k} {v:+.0f}" for k, v in list(top.items())[:3]))


# ---------- 5. Fill in what really happened, once a day is complete ----------
def check_past(con, today):
    con.execute("""UPDATE predictions SET actual = (SELECT pm25 FROM pm25_live l
                   WHERE l.date = predictions.target_date AND l.station = predictions.station)
                   WHERE target_date < ?""", (today.strftime("%Y-%m-%d"),))
    done = pd.read_sql("SELECT * FROM predictions WHERE actual IS NOT NULL", con)
    if len(done):
        print(f"\nTRACK RECORD: {len(done)} checked forecasts")
        print(f"  Model miss            : {(done['pm25_pred'] - done['actual']).abs().mean():.1f} µg/m³")
        print(f"  'Same as today' miss  : {(done['pm25_today'] - done['actual']).abs().mean():.1f} µg/m³")


def main(now=None):
    now = now or pd.Timestamp.now(tz="Asia/Dhaka")
    today = now.tz_localize(None).normalize()
    print(f"Daily run, {now:%d %b %Y %H:%M} Dhaka time")
    con = sqlite3.connect(DB)
    with con:                                                     # save everything, or nothing if it fails
        setup(con)
        update_pm25(con, now)
        hol = pd.read_csv("data/interim/holidays.csv", parse_dates=["date"])
        weather = update_weather(con, today)
        forecast(con, weather, hol, now, today)
        check_past(con, today)
    con.close()


if __name__ == "__main__":
    main()