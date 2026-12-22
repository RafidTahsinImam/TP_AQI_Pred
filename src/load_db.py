import sqlite3
import pandas as pd

con = sqlite3.connect("data/aqi.db")

# 1. Load each cleaned CSV as its own table (replaced on every run)
for name in ["pm25_daily", "weather_daily", "holidays"]:
    df = pd.read_csv(f"data/interim/{name}.csv")
    df.to_sql(name, con, if_exists="replace", index=False)
    print(f"{name:<15} {len(df):>6,} rows")

# 2. SQL Merge
con.executescript("""
DROP TABLE IF EXISTS daily;
CREATE TABLE daily AS
SELECT  w.date,
        p.pm25,
        p.valid_hours,
        w.temp, w.humidity, w.rain, w.wind_speed, w.wind_sin, w.wind_cos, w.pressure,
        CASE WHEN h.date IS NULL THEN 0 ELSE 1 END AS is_holiday,
        h.name AS holiday_name
FROM weather_daily w
LEFT JOIN pm25_daily p ON p.date = w.date
LEFT JOIN (SELECT date, GROUP_CONCAT(name, '; ') AS name
           FROM holidays GROUP BY date) h ON h.date = w.date
ORDER BY w.date;
""")

# 3. Sanity checks
checks = {
    "Rows in daily":                     "SELECT COUNT(*) FROM daily",
    "Days with PM2.5":                   "SELECT COUNT(pm25) FROM daily",
    "Holiday days":                      "SELECT SUM(is_holiday) FROM daily",
    "Duplicate dates":     "SELECT COUNT(*) - COUNT(DISTINCT date) FROM daily",
}
for label, sql in checks.items():
    print(f"{label:<32} {con.execute(sql).fetchone()[0]:>6,}")

con.close()