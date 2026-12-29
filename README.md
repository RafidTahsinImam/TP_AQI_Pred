# Next-Day PM2.5 Forecasting for Dhaka

A course project for W202 Management Information Systems (IBA, University of Dhaka).
It forecasts tomorrow's average PM2.5 in Dhaka from past pollution, weather and the
holiday calendar, then converts the forecast to a US AQI category.

## Data

| Data | Source | Notes |
|---|---|---|
| PM2.5, 2016-2025 | US Embassy Dhaka, from [this public archive](https://github.com/dolekhanhdang/Air-Quality-Data-from-U.S.-Embassies) | Hourly. A day counts only with 18+ valid hours |
| Weather | [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) | Hourly, turned into daily values |
| Holidays | Python `holidays` package | Used for the holiday and Eid features |
| Recent PM2.5 | [OpenAQ](https://openaq.org/), Gulshan and Baridhara stations | Needs a free API key |

The `data/` folder is not in this repo. The scripts below download and rebuild it.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp          # Mac only, needed by LightGBM
cp .env.example .env         # then put your own OpenAQ key in .env
```

**Never commit `.env`.** It is listed in `.gitignore`. If a key is ever pushed, replace it.

## Run order

Run everything from the project folder.

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/extract_pm25.py` | Downloads the embassy PM2.5 files |
| 2 | `python src/clean_pm25.py` | Cleans them into one row per day |
| 3 | `python src/extract_weather.py` | Downloads hourly weather |
| 4 | `python src/clean_weather.py` | Turns it into daily weather |
| 5 | `python src/make_holidays.py` | Lists public holidays |
| 6 | `python src/load_db.py` | Merges everything into `data/aqi.db` |
| 7 | `python src/eda_interim.py` | Makes the EDA tables and figures (data to 2023 only) |
| 8 | `python src/features.py` | Builds the model features |
| 9 | `python src/train.py` | Trains LightGBM and compares it with simple baselines |
| 10 | `python src/evaluate.py` | Checks errors by season and explains the model with SHAP |

Optional, using the OpenAQ stations: `find_stations.py`, `extract_live.py`,
`backtest_live.py` and `run_daily.py`.

## Method notes

- **Split by time:** train to 2022, validate on 2023, test from 2024. Never random.
- **EDA stops at 2023,** so the test period cannot influence the design.
  `notebooks/01_explore.ipynb` is the earlier exploration and does include later data.
- **Main baseline:** tomorrow's PM2.5 equals today's.

## Limitations

- One monitor cannot represent all of Dhaka.
- Training uses the recorded weather for the day being predicted. Real use only has a
  weather forecast, so real errors may be larger. `evaluate.py` also tests the model
  without tomorrow's weather.
- The AQI here is based on PM2.5 only.
