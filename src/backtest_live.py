"""Phase 8, step 3: does the model work on the live station it has never seen?

We replay 2026 day by day on the Gulshan station and compare:
  Tomorrow = today  the simple rule to beat
  Original model    trained on the embassy, 2016-2023
  Updated model     retrained at the start of each month on ALL embassy data plus
                    the Gulshan days already known by then (never the future)

Input : models/lgbm_pm25.joblib, data/interim/{features,pm25_live_daily,weather_daily,holidays}.csv
Output: data/interim/live_backtest.csv, reports/figures/live_backtest.png
"""
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import build_features

STATION = "gulshan"
NEED = ["pm25_next", "pm25_lag0", "pm25_mean7"]
EDGES = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]     # US EPA 2024 PM2.5 categories
read = lambda name: pd.read_csv(f"data/interim/{name}.csv", parse_dates=["date"])

# ---------- 1. Build the live station's features with the shared function ----------
weather = read("weather_daily").set_index("date")
live = read("pm25_live_daily").set_index("date")[STATION].rename("pm25")
gulshan = build_features(weather.join(live), read("holidays")).loc["2026-01-01":].dropna(subset=NEED)
embassy = read("features").set_index("date").dropna(subset=NEED)

saved = joblib.load("models/lgbm_pm25.joblib")
original, FEATS = saved["model"], saved["features"]

# ---------- 2. Replay 2026, one month at a time ----------
parts = []
for month, rows in gulshan.groupby(gulshan.index.to_period("M")):
    known = gulshan[gulshan.index < month.start_time - pd.Timedelta(days=1)]   # answers already in
    past = pd.concat([embassy, known])
    updated = lgb.LGBMRegressor(**original.get_params()).fit(past[FEATS], past["pm25_next"])
    parts.append(pd.DataFrame({"actual": rows["pm25_next"], "Tomorrow = today": rows["pm25_lag0"],
                               "Original model": original.predict(rows[FEATS]),
                               "Updated model": updated.predict(rows[FEATS])}, index=rows.index))
bt = pd.concat(parts)
bt.index = bt.index + pd.Timedelta(days=1)                    # label by the day predicted
bt.index.name = "target_date"

# ---------- 3. Score ----------
methods = ["Tomorrow = today", "Original model", "Updated model"]
err = bt[methods].sub(bt["actual"], axis=0)
cat = lambda s: pd.cut(s.round(1), EDGES, labels=False)
table = pd.DataFrame({"MAE": err.abs().mean(), "RMSE": (err ** 2).mean() ** 0.5, "Bias": err.mean(),
                      "Category %": [100 * (cat(bt[m]) == cat(bt["actual"])).mean() for m in methods]})
print(f"LIVE BACKTEST: {STATION}, {len(bt)} days, {bt.index.min().date()} to {bt.index.max().date()}")
print(table.round(1).to_string())

season = bt.index.month.map(lambda m: "Winter" if m in (12, 1, 2) else "Pre-monsoon" if m <= 5
                            else "Monsoon" if m <= 9 else "Post-monsoon")
by = err.abs().groupby(season).mean()
by.insert(0, "days", bt.groupby(season).size())
print("\nMAE BY SEASON")
print(by.round(1).to_string())

# ---------- 4. Save ----------
bt.round(1).to_csv("data/interim/live_backtest.csv")
full = bt.asfreq("D")
Path("reports/figures").mkdir(parents=True, exist_ok=True)
plt.figure(figsize=(13, 4))
plt.plot(full.index, full["actual"], color="black", lw=1, label="Actual (Gulshan sensor)")
plt.plot(full.index, full["Updated model"], color="tab:orange", lw=1.2, label="Updated model")
plt.title("Next-day PM2.5 forecasts at a station the model was not built on, 2026")
plt.ylabel("PM2.5 (µg/m³)"); plt.legend()
plt.savefig("reports/figures/live_backtest.png", dpi=150, bbox_inches="tight")
print("\nSaved live_backtest.csv and reports/figures/live_backtest.png")