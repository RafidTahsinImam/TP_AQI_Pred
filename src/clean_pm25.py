"""Clean the US Embassy Dhaka PM2.5 files into one daily table.

Input : data/raw/embassy/<year>/Dhaka_PM2.5_*.csv  (hourly, local time)
Output: data/interim/pm25_daily.csv   (one row per day)
        data/interim/pm25_cleaning_log.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("data/raw/embassy")
OUT = Path("data/interim")
MIN_HOURS = 18          # a day counts only with at least 18 valid hours

log = []                # one row per cleaning step: what happened, how many rows

def note(step, n):
    log.append({"step": step, "rows": n})
    print(f"{step:<45} {n:>8,}")

# 1. Load every PM2.5 file. YTD files first, so they win when we de-duplicate.
files = sorted(RAW.rglob("Dhaka_PM2.5_*.csv"), key=lambda p: ("YTD" not in p.name, p.name))
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
note(f"Loaded {len(files)} PM2.5 files", len(df))

# 2. Parse local timestamps, e.g. "2024-01-01 01:00 AM"
df["time"] = pd.to_datetime(df["Date (LT)"], format="%Y-%m-%d %I:%M %p")

# 3. Remove duplicate hours (YTD and MTD files overlap)
df = df.drop_duplicates(subset="time", keep="first")
note("After removing duplicate hours", len(df))

# 4. Keep only valid readings with a real value (-999 means missing)
df = df[df["QC Name"] == "Valid"]
note("After keeping QC = Valid", len(df))
df = df[df["Raw Conc."] >= 0]
note("After removing negative / -999 values", len(df))

# 5. Hourly -> daily mean, only for days with enough valid hours
df = df.set_index("time").sort_index()
daily = df["Raw Conc."].resample("D").agg(["mean", "count"])
daily.columns = ["pm25", "valid_hours"]
note("Calendar days in range", len(daily))
daily.loc[daily["valid_hours"] < MIN_HOURS, "pm25"] = np.nan
note(f"Days with >= {MIN_HOURS} valid hours (kept)", daily["pm25"].notna().sum())

# 6. Save
OUT.mkdir(parents=True, exist_ok=True)
daily["pm25"] = daily["pm25"].round(1)
daily.index.name = "date"
daily.to_csv(OUT / "pm25_daily.csv")
pd.DataFrame(log).to_csv(OUT / "pm25_cleaning_log.csv", index=False)

print("\nDate range:", daily.index.min().date(), "to", daily.index.max().date())
print(daily["pm25"].describe().round(1))