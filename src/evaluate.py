"""Phase 7: where does the model do well, where does it fail, and why?

Input : models/lgbm_pm25.joblib, data/interim/test_predictions.csv, data/aqi.db
Output: charts in reports/figures/, data/interim/worst_days.csv
"""
import sqlite3
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")                        # save charts to files, don't open windows
import matplotlib.pyplot as plt
import pandas as pd
import shap

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

def save(name):
    plt.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close()

# ---------- 1. Load the model, its test predictions and the features ----------
saved = joblib.load("models/lgbm_pm25.joblib")
model, FEATS = saved["model"], saved["features"]
pred = pd.read_csv("data/interim/test_predictions.csv", parse_dates=["target_date"]).set_index("target_date")

con = sqlite3.connect("data/aqi.db")
df = pd.read_sql("SELECT * FROM features", con, parse_dates=["date"]).set_index("date")
con.close()
df = df.dropna(subset=["pm25_next", "pm25_lag0", "pm25_mean7"])
df.index = df.index + pd.Timedelta(days=1)   # label each row by the day being predicted
X = df.loc[pred.index, FEATS]

# ---------- 2. Error by season ----------
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
          6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"}
pred["error"] = pred["LightGBM"] - pred["actual"]          # + = guessed too high
by = pred.assign(season=pred.index.month.map(SEASON),
                 model_miss=pred["error"].abs(),
                 today_miss=(pred["Tomorrow = today"] - pred["actual"]).abs()).groupby("season")
season = pd.DataFrame({"days": by.size(), "avg PM2.5": by["actual"].mean(), "model MAE": by["model_miss"].mean(),
                       "today MAE": by["today_miss"].mean(), "bias": by["error"].mean()})
season["miss as % of avg"] = 100 * season["model MAE"] / season["avg PM2.5"]
print("ERROR BY SEASON (test period)")
print(season.round(1).to_string())

# ---------- 3. The 10 worst days ----------
worst = pred.loc[pred["error"].abs().nlargest(10).index, ["actual", "LightGBM", "error"]]
worst = worst.join(X[["pm25_lag0", "rain_next", "wind_speed_next", "days_from_eid_next"]]).round(1)
print("\n10 WORST DAYS")
print(worst.to_string())
worst.to_csv("data/interim/worst_days.csv")

# ---------- 4. Chart: actual vs predicted ----------
full = pred.asfreq("D")                      # leaves gaps where data is missing
plt.figure(figsize=(13, 4))
plt.plot(full.index, full["actual"], label="Actual", color="black", lw=1)
plt.plot(full.index, full["LightGBM"], label="Predicted", color="tab:orange", lw=1.2)
plt.title("Dhaka PM2.5: next-day forecast vs actual (test period)")
plt.ylabel("PM2.5 (µg/m³)"); plt.legend()
save("actual_vs_predicted.png")

# ---------- 5. SHAP: what drives the forecasts? ----------
sv = shap.TreeExplainer(model)(X)
top = pd.Series(abs(sv.values).mean(axis=0), index=FEATS).sort_values(ascending=False)
print("\nTOP 10 FEATURES (average push on the forecast, µg/m³)")
print(top.head(10).round(1).to_string())

shap.plots.beeswarm(sv, max_display=15, show=False)
save("shap_summary.png")
day = pred["actual"].idxmax()                # explain the most polluted test day
shap.plots.waterfall(sv[pred.index.get_loc(day)], max_display=10, show=False)
save("shap_worst_pollution_day.png")
print(f"\nExplained day: {day.date()}, actual {pred.loc[day, 'actual']}, predicted {pred.loc[day, 'LightGBM']}")

# ---------- 6. How much does tomorrow's weather help? ----------
weather_next = ["temp_next", "humidity_next", "rain_next", "wind_speed_next",
                "wind_sin_next", "wind_cos_next", "pressure_next"]
fewer = [c for c in FEATS if c not in weather_next]
past = df.loc[:pred.index.min() - pd.Timedelta(days=1)]
blind = lgb.LGBMRegressor(**model.get_params()).fit(past[fewer], past["pm25_next"])
mae_blind = (blind.predict(X[fewer]) - pred["actual"]).abs().mean()
print("\nVALUE OF TOMORROW'S WEATHER (test MAE)")
print(f"With tomorrow's actual weather : {pred['error'].abs().mean():.1f}")
print(f"With no weather for tomorrow   : {mae_blind:.1f}")
print(f"Tomorrow = today               : {(pred['Tomorrow = today'] - pred['actual']).abs().mean():.1f}")
print(f"\nCharts saved in {FIG}/")