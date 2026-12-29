"""EDA for the W202 interim report: summary tables and five figures.

Only days up to 31 December 2023 are used. 2024 onward is the test period,
so it stays out of every number and chart here.

Input : data/interim/{pm25_daily,weather_daily,holidays}.csv
Output: reports/interim/*.png and *.csv
Run   : python src/eda_interim.py   (from the project folder)
"""
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

IN, OUT = Path("data/interim"), Path("reports/interim")
OUT.mkdir(parents=True, exist_ok=True)
CUTOFF = "2023-12-31"
UNIT = "PM2.5 (µg/m³)"
BLUE, RED, INK, GREY = "#2a78d6", "#c9403a", "#333333", "#8a8a8a"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 11})


def save(name):
    plt.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


# ---------- 1. Load and cut off the test period ----------
read = lambda n: pd.read_csv(IN / f"{n}.csv", parse_dates=["date"])
df = read("pm25_daily").set_index("date").join(read("weather_daily").set_index("date")).loc[:CUTOFF]
hol = read("holidays")
pm = df["pm25"]
print(f"{df.index.min().date()} to {df.index.max().date()}: {len(df):,} days, "
      f"{pm.notna().sum():,} usable, {pm.isna().sum()} missing ({100 * pm.isna().mean():.1f}%)")

# ---------- 2. Table: descriptive statistics ----------
COLS = {"pm25": "PM2.5 (µg/m³)", "temp": "Temperature (°C)", "humidity": "Humidity (%)",
        "rain": "Rain (mm/day)", "wind_speed": "Wind speed (km/h)", "pressure": "Pressure (hPa)"}
used = df[pm.notna()]
desc = pd.DataFrame({"N": used[list(COLS)].count(), "Mean": used[list(COLS)].mean(), "SD": used[list(COLS)].std(),
                     "Min": used[list(COLS)].min(), "Median": used[list(COLS)].median(),
                     "Max": used[list(COLS)].max(), "Skewness": used[list(COLS)].skew(),
                     "Kurtosis": used[list(COLS)].kurt()}).rename(index=COLS).round(2)
desc.to_csv(OUT / "table_descriptives.csv")
print("\n", desc.to_string())

# ---------- 3. Table: share of days in each AQI category (US EPA 2024) ----------
EDGES = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
NAMES = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
c = pd.cut(pm.dropna(), EDGES, labels=NAMES).value_counts().reindex(NAMES)
cats = pd.DataFrame({"Days": c, "Percent": (100 * c / c.sum()).round(1)})
cats.to_csv(OUT / "table_aqi_categories.csv")
print("\n", cats.to_string())

# ---------- 4. Figure 1: distribution, raw and log ----------
x = pm.dropna()
print(f"\nSkewness raw {x.skew():.2f}, log {np.log(x).skew():.2f}")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].hist(x, bins=40, color=BLUE, edgecolor="white", lw=0.6)
ax[0].set(xlabel=UNIT, ylabel="Days", title="(a) Distribution")
for a, v, t in [(ax[1], x, "(b) Q-Q plot, raw values"), (ax[2], np.log(x), "(c) Q-Q plot, log values")]:
    (q, s), (m, b, _) = stats.probplot(v)
    a.scatter(q, s, s=6, color=BLUE)
    a.plot(q, m * q + b, color=INK, lw=1)
    a.set(title=t, xlabel="Normal quantiles", ylabel="Observed")
plt.tight_layout()
save("fig1_distribution.png")

# ---------- 5. Figure 2: season ----------
M = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
bp = plt.figure(figsize=(9, 4)).gca().boxplot(
    [x[x.index.month == k] for k in range(1, 13)], tick_labels=M, patch_artist=True, widths=0.6,
    flierprops=dict(marker="o", ms=2.5, mfc=GREY, mec="none"), medianprops=dict(color="white", lw=1.8))
for b in bp["boxes"]:
    b.set(facecolor=BLUE, edgecolor=BLUE)
plt.ylabel(UNIT)
save("fig2_monthly.png")
print("\nMonthly mean:", x.groupby(x.index.month).mean().round(0).astype(int).tolist())

# ---------- 6. Figure 3: correlation matrix (Spearman, because PM2.5 is skewed) ----------
d = pd.DataFrame({"PM2.5 tomorrow": pm.shift(-1), "PM2.5 today": pm, "PM2.5 7-day mean": pm.rolling(7, min_periods=6).mean()})
for col, lab in [("temp", "Temperature"), ("humidity", "Humidity"), ("rain", "Rain"),
                 ("wind_speed", "Wind speed"), ("pressure", "Pressure")]:
    d[lab + " tomorrow"] = df[col].shift(-1)
d = d.dropna()
r = d.corr("spearman")
r.round(2).to_csv(OUT / "table_correlations.csv")
fig, ax = plt.subplots(figsize=(8, 6.5))
cmap = LinearSegmentedColormap.from_list("div", [RED, "#f0efec", BLUE])
im = ax.imshow(r.where(~np.triu(np.ones(r.shape, bool), 1)), cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(r)), r.columns, rotation=40, ha="right")
ax.set_yticks(range(len(r)), r.columns)
for i in range(len(r)):
    for j in range(i + 1):
        ax.text(j, i, f"{r.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(r.iloc[i, j]) > 0.65 else INK)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.colorbar(im, shrink=0.7, label=f"Spearman correlation (n = {len(d):,})")
save("fig3_correlation.png")
print("\nCorrelation with PM2.5 tomorrow:\n", r["PM2.5 tomorrow"].round(2).to_string())

# ---------- 7. Table: multicollinearity (VIF) ----------
X = d.drop(columns="PM2.5 tomorrow")
vif = pd.Series(np.diag(np.linalg.inv(X.corr().values)), index=X.columns, name="VIF").round(1)
vif.to_csv(OUT / "table_vif.csv")
print("\nVIF:\n", vif.to_string())

# ---------- 8. Figure 4: persistence ----------
pair = pd.DataFrame({"today": pm, "tomorrow": pm.shift(-1)}).dropna()
plt.figure(figsize=(4.8, 4.8))
plt.scatter(pair["today"], pair["tomorrow"], s=6, alpha=0.35, color=BLUE, lw=0)
top = pair.max().max()
plt.plot([0, top], [0, top], color=INK, lw=1, ls="--")
plt.annotate("tomorrow = today", (top * .93, top * .93), xytext=(-8, 4), textcoords="offset points", ha="right")
plt.xlabel("PM2.5 today (µg/m³)"); plt.ylabel("PM2.5 tomorrow (µg/m³)")
save("fig4_persistence.png")
print(f"\nToday vs tomorrow: Pearson r = {pair.corr().iloc[0, 1]:.2f}, n = {len(pair):,}, "
      f"mean absolute change {(pair['tomorrow'] - pair['today']).abs().mean():.1f}")

# ---------- 9. Figure 5: Eid, each one against its own earlier level ----------
days = hol.loc[hol["name"].str.contains("Eid"), "date"].sort_values().drop_duplicates()
rows = []
for s in days[days.diff() != pd.Timedelta(days=1)]:
    base = pm.loc[s - pd.Timedelta(days=21): s - pd.Timedelta(days=8)].mean()
    if pd.notna(base) and s + pd.Timedelta(days=10) <= pm.index.max():
        rows += [{"eid": s, "day": k, "ratio": pm.get(s + pd.Timedelta(days=k), np.nan) / base} for k in range(-7, 11)]
ev = pd.DataFrame(rows).dropna()
g = ev.groupby("day")["ratio"]
plt.figure(figsize=(9, 4))
plt.fill_between(g.median().index, g.quantile(.25), g.quantile(.75), color=BLUE, alpha=.18, lw=0, label="Middle 50% of Eids")
plt.plot(g.median(), color=BLUE, lw=2, marker="o", label="Median")
plt.axhline(1, color=GREY, lw=1); plt.axvline(0, color=INK, lw=1, ls="--")
plt.xticks(range(-7, 11)); plt.xlabel("Days from the start of the Eid holiday"); plt.ylabel("PM2.5 relative to\npre-Eid level (= 1)")
plt.legend(frameon=False)
save("fig5_eid.png")
print(f"\nEids used: {ev['eid'].nunique()}. Median ratio by day:\n", g.median().round(2).to_dict())
print(f"\nPython {platform.python_version()}, pandas {pd.__version__}, SciPy {scipy.__version__}, "
      f"matplotlib {matplotlib.__version__}  <- state YOUR versions in the report")
