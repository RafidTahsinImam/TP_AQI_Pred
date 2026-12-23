"""Build the model's feature table from the merged daily table.

Each row = we stand on day t (the evening) and predict PM2.5 on day t+1.
Every feature uses only what we would know on the evening of day t,
plus tomorrow's weather (in real use this comes from a weather forecast).

Input : data/aqi.db  tables daily, holidays
Output: data/aqi.db  table features  (+ data/interim/features.csv)
"""
import sqlite3
import numpy as np
import pandas as pd

DB = "data/aqi.db"
LOCKDOWN = ("2020-03-26", "2020-05-30")   # Bangladesh COVID general holiday (approximate)
EID_BEFORE, EID_AFTER = 2, 5              # eid_window: 2 days before to 5 days after Eid
EID_RANGE = 10                            # days_from_eid is counted within +-10 days
FAR = 99                                  # value used when no Eid is near

con = sqlite3.connect(DB)
df = pd.read_sql("SELECT * FROM daily", con, parse_dates=["date"]).set_index("date").sort_index()
hol = pd.read_sql("SELECT * FROM holidays", con, parse_dates=["date"])

# ---------- 1. Target: tomorrow's PM2.5 ----------
df["pm25_next"] = df["pm25"].shift(-1)

# ---------- 2. Pollution history (known on day t) ----------
for k in [0, 1, 2, 6]:
    df[f"pm25_lag{k}"] = df["pm25"].shift(k)            # lag0 = today
for w in [3, 7]:
    roll = df["pm25"].rolling(w, min_periods=w - 1)
    df[f"pm25_mean{w}"] = roll.mean()
    df[f"pm25_std{w}"] = roll.std()

# ---------- 3. Weather: tomorrow's conditions + rain memory ----------
weather = ["temp", "humidity", "rain", "wind_speed", "wind_sin", "wind_cos", "pressure"]
for col in weather:
    df[f"{col}_next"] = df[col].shift(-1)

df["rain_3d"] = df["rain"].rolling(3, min_periods=1).sum()   # rain over the last 3 days
rainy = df["rain"] >= 1.0                                    # a "rainy day" = at least 1 mm
groups = rainy.cumsum()
df["days_since_rain"] = df.groupby(groups).cumcount()        # 0 on a rainy day, then 1, 2, ...
df.loc[groups == 0, "days_since_rain"] = np.nan              # unknown before the first rainy day

# ---------- 4. Calendar features for the day we predict (t+1) ----------
target_day = df.index + pd.Timedelta(days=1)
month = target_day.month
df["month_sin"] = np.sin(2 * np.pi * month / 12)
df["month_cos"] = np.cos(2 * np.pi * month / 12)
df["dow_next"] = target_day.dayofweek                         # 0 = Monday ... 4 = Friday
df["is_weekend_next"] = target_day.dayofweek.isin([4, 5]).astype(int)   # Fri-Sat in Bangladesh

holiday_dates = set(hol["date"])
df["is_holiday_next"] = [int(d in holiday_dates) for d in target_day]

# Eid: the first day of each Eid (a holiday can span several listed days)
eid_days = hol.loc[hol["name"].str.contains("Eid"), "date"].sort_values().drop_duplicates()
eid_starts = eid_days[eid_days.diff() != pd.Timedelta(days=1)].values   # first day of each run


def days_from_nearest_eid(day):
    diffs = (day - eid_starts) / np.timedelta64(1, "D")       # + = after Eid, - = before
    nearest = diffs[np.argmin(np.abs(diffs))]
    return int(nearest) if abs(nearest) <= EID_RANGE else FAR


df["days_from_eid_next"] = [days_from_nearest_eid(np.datetime64(d)) for d in target_day]
d = df["days_from_eid_next"]
df["eid_window_next"] = ((d >= -EID_BEFORE) & (d <= EID_AFTER)).astype(int)

lo, hi = pd.Timestamp(LOCKDOWN[0]), pd.Timestamp(LOCKDOWN[1])
df["lockdown_next"] = ((target_day >= lo) & (target_day <= hi)).astype(int)

# ---------- 5. Save ----------
drop = ["valid_hours", "holiday_name", "is_holiday"]           # helpers, not model inputs
feat = df.drop(columns=drop).reset_index()
feat["date"] = feat["date"].dt.strftime("%Y-%m-%d")
feat.to_sql("features", con, if_exists="replace", index=False)
feat.to_csv("data/interim/features.csv", index=False)
con.close()

usable = feat["pm25_next"].notna().sum()
print(f"Feature table: {len(feat):,} rows x {feat.shape[1]} columns")
print(f"Rows with a target (usable for training): {usable:,}")
print(f"Eid-window days: {feat['eid_window_next'].sum()} | lockdown days: {feat['lockdown_next'].sum()}")
print("Columns:", ", ".join(feat.columns))