"""Phase 8, step 1: which PM2.5 stations near the old embassy site are still live?

Needs a free OpenAQ key, stored in a file called .env as:  OPENAQ_API_KEY=your-key
Output: data/interim/live_stations.csv
"""
import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

EMBASSY = "23.80,90.42"                      # same point as our weather data
RADIUS_M = 15_000                            # search within 15 km
EMBASSY_END = pd.Timestamp("2025-03-24", tz="UTC")   # last day of the embassy record
PM25 = 2                                     # OpenAQ's ID number for PM2.5

load_dotenv()
key = os.getenv("OPENAQ_API_KEY")
if not key:
    raise SystemExit("No key found. Add OPENAQ_API_KEY=... to the .env file and save it.")

# ---------- 1. Ask OpenAQ for every PM2.5 station in range ----------
r = requests.get("https://api.openaq.org/v3/locations", headers={"X-API-Key": key}, timeout=60,
                 params={"coordinates": EMBASSY, "radius": RADIUS_M, "parameters_id": PM25, "limit": 1000})
if r.status_code in (401, 403):
    raise SystemExit("OpenAQ rejected the key. Check for typos or extra spaces in .env")
r.raise_for_status()

def when(value):                             # some stations have no dates
    return pd.to_datetime(value["utc"], utc=True) if value else pd.NaT

# ---------- 2. Keep the details we need to choose ----------
rows = []
for loc in r.json()["results"]:
    sensor = next((s for s in loc["sensors"] if s["parameter"]["id"] == PM25), None)
    if sensor is None:
        continue
    rows.append({"location_id": loc["id"], "sensor_id": sensor["id"], "name": loc["name"],
                 "provider": (loc.get("provider") or {}).get("name"),
                 "reference_grade": loc.get("isMonitor"),
                 "km_away": round((loc.get("distance") or 0) / 1000, 1),
                 "first": when(loc.get("datetimeFirst")), "last": when(loc.get("datetimeLast"))})
if not rows:
    raise SystemExit("No PM2.5 stations found in this area.")
df = pd.DataFrame(rows)

# ---------- 3. Is it live, and does it overlap with the embassy record? ----------
now = pd.Timestamp.now(tz="UTC")
df["live"] = (now - df["last"]) < pd.Timedelta(days=2)
df["days_of_history"] = (df["last"] - df["first"]).dt.days
df["overlap_days"] = (df["last"].clip(upper=EMBASSY_END) - df["first"]).dt.days.clip(lower=0)
df["first"], df["last"] = df["first"].dt.date, df["last"].dt.date

live = df[df["live"]].sort_values(["overlap_days", "days_of_history"], ascending=False)
print(f"{len(df)} PM2.5 stations found, {len(live)} still live\n")
print(live.drop(columns="live").head(15).to_string(index=False))
old = df[~df["live"]].sort_values("days_of_history", ascending=False)
print("\nNo longer live (longest records):")
print(old.drop(columns=["live", "overlap_days"]).head(5).to_string(index=False))

Path("data/interim").mkdir(parents=True, exist_ok=True)
df.to_csv("data/interim/live_stations.csv", index=False)
print("\nSaved data/interim/live_stations.csv")