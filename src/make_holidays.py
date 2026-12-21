"""List Bangladesh public holidays for 2016-2027.

Output: data/interim/holidays.csv
"""
from pathlib import Path
import holidays
import pandas as pd

bd = holidays.country_holidays("BD", years=range(2016, 2028), language="en_US")
df = pd.DataFrame(sorted(bd.items()), columns=["date", "name"])

Path("data/interim").mkdir(parents=True, exist_ok=True)
df.to_csv("data/interim/holidays.csv", index=False)
print(f"{len(df)} holidays saved")
print(df[df["name"].str.contains("Eid", case=False)].tail(10))
