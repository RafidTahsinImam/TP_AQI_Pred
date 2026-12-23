"""Train and test the next-day PM2.5 model.

Input : data/aqi.db  table features
Output: models/lgbm_pm25.joblib, data/interim/test_predictions.csv
"""
import sqlite3
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

TARGET = "pm25_next"
NOT_FEATURES = ["date", "pm25", TARGET]      # pm25 is the same column as pm25_lag0

# ---------- 1. Load, keeping only days we can score fairly ----------
con = sqlite3.connect("data/aqi.db")
df = pd.read_sql("SELECT * FROM features", con, parse_dates=["date"]).set_index("date")
con.close()
df = df.dropna(subset=[TARGET, "pm25_lag0", "pm25_mean7"])   # the baselines need these
FEATS = [c for c in df.columns if c not in NOT_FEATURES]

# ---------- 2. Split by time, never randomly ----------
train = df.loc[:"2022-12-31"]
val = df.loc["2023-01-01":"2023-12-31"]
test = df.loc["2024-01-01":]
for name, part in [("train", train), ("validation", val), ("test", test)]:
    print(f"{name:<11}{len(part):>6,} days  {part.index.min().date()} to {part.index.max().date()}")

# ---------- 3. Baselines ----------
def baselines(history, part):
    by_month = history.groupby(history.index.month)[TARGET].mean()
    return {
        "Tomorrow = today": part["pm25_lag0"],
        "7-day average": part["pm25_mean7"],
        "Monthly average": pd.Series(part.index.month, index=part.index).map(by_month),
    }

# ---------- 4. Scoring ----------
EDGES = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]     # US EPA 2024 PM2.5 categories

def score(actual, pred):
    err = np.asarray(pred) - np.asarray(actual)
    same = pd.cut(np.round(actual, 1), EDGES, labels=False) == pd.cut(np.round(pred, 1), EDGES, labels=False)
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()), "Category %": 100 * same.mean()}

def table(preds, part):
    return pd.DataFrame({k: score(part[TARGET], v) for k, v in preds.items()}).T.round(1)

# ---------- 5. Train; validation decides how many trees ----------
params = dict(learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
model = lgb.LGBMRegressor(n_estimators=3000, **params)
model.fit(train[FEATS], train[TARGET], eval_X=val[FEATS], eval_y=val[TARGET],
          eval_metric="l1", callbacks=[lgb.early_stopping(100, verbose=False)])
print(f"\nBest number of trees: {model.best_iteration_}")
print("\nVALIDATION (2023)")
print(table({**baselines(train, val), "LightGBM": model.predict(val[FEATS])}, val))

# ---------- 6. Refit on train + validation, then score the test period ----------
history = pd.concat([train, val])
final = lgb.LGBMRegressor(n_estimators=model.best_iteration_, **params)
final.fit(history[FEATS], history[TARGET])
preds = {**baselines(history, test), "LightGBM": final.predict(test[FEATS])}
result = table(preds, test)
print("\nTEST (2024 onward)")
print(result)
gain = 100 * (1 - result.loc["LightGBM", "MAE"] / result.loc["Tomorrow = today", "MAE"])
print(f"\nLightGBM error vs 'tomorrow = today': {gain:.1f}% lower")

# ---------- 7. Save ----------
Path("models").mkdir(exist_ok=True)
joblib.dump({"model": final, "features": FEATS}, "models/lgbm_pm25.joblib")
out = pd.DataFrame({"actual": test[TARGET], **preds}, index=test.index).round(1)
out.index = out.index + pd.Timedelta(days=1)                 # label by the day predicted
out.index.name = "target_date"
out.to_csv("data/interim/test_predictions.csv")
print("Saved the model and test predictions")