"""Feature pipeline: download, clean, build features, save to Hopsworks.

First time only:  python feature_pipeline.py --backfill
Every hour:       python feature_pipeline.py
"""
import sys

import pandas as pd

from data_sources import get_live_observations, get_raw_data
from features import add_features, add_targets, clean
from store import connect, save_table

# The Karachi sensors started at the end of June 2025
BACKFILL_START = pd.Timestamp("2025-07-01", tz="UTC")
HOURLY_DAYS = 8      # days to download, enough for the 24 hour averages
SAVE_DAYS = 5        # days to save again, which also fills in targets that are now known

backfill = "--backfill" in sys.argv
now = pd.Timestamp.now(tz="UTC").floor("h")
start = BACKFILL_START if backfill else now.floor("D") - pd.Timedelta(days=HOURLY_DAYS)

print(f"1. Downloading {start:%Y-%m-%d} to {now:%Y-%m-%d %H:%M} UTC")
raw = get_raw_data(start, now)

print("2. Building features and targets")
table = add_targets(add_features(clean(raw)))
inputs = [c for c in table.columns if not c.startswith("target_")]
table = table.dropna(subset=inputs)      # targets may be empty: the newest 24 hours
if not backfill:
    # The first days only exist to calculate averages, so they are not saved again
    table = table[table["time"] >= now - pd.Timedelta(days=SAVE_DAYS)]
if table.empty:
    raise SystemExit("No complete rows. Nothing was saved.")
print(f"   {len(table)} complete rows, newest is {table['time'].max():%Y-%m-%d %H:%M} UTC")

if backfill:
    has_pm25 = raw["pm2_5"].notna().mean()
    print("\n===== QUALITY CHECK =====")
    print(f"Hours with real PM2.5:   {has_pm25:.0%}")
    print(f"Rows ready for training: {len(table.dropna())}")
    print(f"Sensors per hour:        {raw['sensor_count'].mean():.1f} on average")
    print(f"PM2.5 average:           sensors {raw['pm2_5'].mean():.1f}, "
          f"Open-Meteo {raw['om_pm2_5'].mean():.1f}")
    print(f"They move together:      {raw['pm2_5'].corr(raw['om_pm2_5']):.2f} (1 is perfect)")
    print(table[["aqi", "pm2_5", "temperature", "humidity", "uv_index", "wind_speed"]]
          .describe().loc[["min", "mean", "max"]].round(1).to_string())
    print()
    if has_pm25 < 0.6:
        raise SystemExit("Too many hours have no real PM2.5. Nothing was saved.")

print("3. Reading the live sources")
live = get_live_observations()

print("4. Saving to Hopsworks")
feature_store = connect()
# The features matter most, so they are saved first and must succeed
features = save_table(feature_store, "weather_features",
                      "Hourly features and 24 hour ahead targets, Karachi", table)
for name, description, rows in (
        ("weather_raw", "Raw hourly weather and pollution, Karachi", raw),
        ("live_observations",
         "Live OpenWeather and University of Karachi station readings", live)):
    try:
        save_table(feature_store, name, description, rows)
    except Exception as error:
        # The next run sends the last 8 days of raw data again
        print(f"WARNING: {name} was not saved in this run: {type(error).__name__}")

if backfill:
    print("5. Reading it back to check")
    saved = features.read()
    print(f"   Hopsworks has {len(saved)} feature rows, "
          f"{saved['time'].min()} to {saved['time'].max()}")

print("DONE")