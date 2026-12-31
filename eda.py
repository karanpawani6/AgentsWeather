"""Step 8: explore the data (EDA) and measure the simple guess models must beat.

Reads weather_features from Hopsworks and saves charts in reports/eda.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                # save pictures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from store import VERSION, connect

FOLDER = Path("reports/eda")
FOLDER.mkdir(parents=True, exist_ok=True)

BLUE, INK, GREY, LINE = "#257de0", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "font.size": 10,
    "axes.edgecolor": LINE, "axes.labelcolor": GREY, "axes.titlecolor": INK,
    "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True, "grid.color": LINE,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold"})

METRICS = {"aqi": "AQI (US)", "temperature": "Temperature (°C)",
           "precipitation": "Rain (mm per hour)", "humidity": "Humidity (%)",
           "uv_index": "UV index", "wind_speed": "Wind speed (m/s)"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def six_charts(title, file, draw, names=METRICS):
    """Draw one small chart for each metric."""
    figure, axes = plt.subplots(3, 2, figsize=(12, 9.5), layout="constrained")
    for axis, (column, label) in zip(axes.flat, names.items()):
        draw(axis, column)
        axis.set_title(label)
    figure.suptitle(title, fontsize=14, fontweight="bold", color=INK, x=0.01, ha="left")
    figure.savefig(FOLDER / file, dpi=130)
    plt.close(figure)


store = connect()
data = store.get_feature_group("weather_features", version=VERSION).read()
data["time"] = pd.to_datetime(data["time"], utc=True)
data = data.sort_values("time").reset_index(drop=True)
data["local"] = data["time"].dt.tz_convert("Asia/Karachi")
live = store.get_feature_group("live_observations", version=VERSION).read()

print("\n===== 1. IS THE HOURLY PIPELINE WORKING? =====")
age = (pd.Timestamp.now(tz="UTC") - data["time"].max()).total_seconds() / 3600
expected = int((data["time"].max() - data["time"].min()).total_seconds() / 3600) + 1
print(f"Rows: {len(data)}, from {data['local'].min():%Y-%m-%d} to "
      f"{data['local'].max():%Y-%m-%d %H:%M} Karachi time")
print(f"Newest row is {age:.1f} hours old")
print(f"Hours left out because data was missing: {expected - len(data)}")
print(f"Live observations saved: {len(live)}")

print("\n===== 2. SUMMARY OF EACH METRIC =====")
summary = data[list(METRICS)].describe(percentiles=[0.05, 0.5, 0.95]).T.round(1)
summary = summary[["min", "5%", "50%", "mean", "95%", "max"]]
summary.to_csv(FOLDER / "summary.csv")
print(summary.to_string())
print(f"Hours with rain: {data['is_rain'].mean():.1%}")

print("\n===== 3. PATTERNS =====")
by_hour = data.groupby("hour")[["pm2_5", "temperature", "uv_index", "wind_speed"]].mean()
by_month = data.groupby("month")[["aqi", "temperature"]].mean()
print(f"Dirtiest hour:  {int(by_hour['pm2_5'].idxmax())}:00, PM2.5 {by_hour['pm2_5'].max():.0f}")
print(f"Cleanest hour:  {int(by_hour['pm2_5'].idxmin())}:00, PM2.5 {by_hour['pm2_5'].min():.0f}")
print(f"Dirtiest month: {MONTHS[int(by_month['aqi'].idxmax()) - 1]}, AQI {by_month['aqi'].max():.0f}")
print(f"Cleanest month: {MONTHS[int(by_month['aqi'].idxmin()) - 1]}, AQI {by_month['aqi'].min():.0f}")
print(f"Hours with AQI above 150 (unhealthy): {(data['aqi'] > 150).mean():.1%}")

days = data.set_index("local")


def draw_history(axis, column):
    # reindex keeps gaps in the data visible, instead of joining across them
    daily = days[column].resample("D").mean()
    axis.plot(daily.index, daily.values, color=BLUE, linewidth=1.5)
    axis.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
    axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))


def draw_hours(axis, column):
    average = data.groupby("hour")[column].mean()
    axis.plot(average.index, average.values, color=BLUE, linewidth=2)
    axis.set_xticks(range(0, 24, 3))
    axis.set_xlabel("Hour of the day (Karachi)")


def draw_months(axis, column):
    average = data.groupby("month")[column].mean().reindex(range(1, 13))
    axis.bar(range(12), average.values, color=BLUE, width=0.65)
    axis.set_xticks(range(12), MONTHS)
    axis.grid(axis="x", visible=False)


def draw_spread(axis, column):
    values = data[column]
    if column == "precipitation":
        values = values[data["is_rain"] == 1]       # most hours are dry
        axis.set_xlabel("Rainy hours only")
    axis.hist(values.dropna(), bins=40, color=BLUE, edgecolor="#ffffff", linewidth=0.6)
    axis.set_ylabel("Number of hours")


six_charts("Daily average since July 2025", "1_history.png", draw_history)
# AQI is a 24 hour average, so its daily rhythm is hidden. PM2.5 shows it.
hourly_names = {"pm2_5": "PM2.5 (µg/m³)", **{k: v for k, v in METRICS.items() if k != "aqi"}}
six_charts("Average by hour of the day", "2_by_hour.png", draw_hours, hourly_names)
six_charts("Average by month", "3_by_month.png", draw_months)
six_charts("How often each value happens", "4_spread.png", draw_spread)

inputs = [c for c in data.columns
          if not c.startswith("target_") and c not in ("time", "time_id", "local")
          and data[c].nunique() > 1]
links = data[inputs].corrwith(data["target_aqi"]).dropna()
top = links.reindex(links.abs().sort_values(ascending=False).index)[:12][::-1]
figure, axis = plt.subplots(figsize=(9, 5.5), layout="constrained")
axis.barh(top.index, top.values, color=BLUE, height=0.6)
for row, value in enumerate(top.values):
    axis.annotate(f"{value:.2f}", (value, row), xytext=(4 if value >= 0 else -4, 0),
                  textcoords="offset points", va="center", color=INK,
                  ha="left" if value >= 0 else "right")
axis.margins(x=0.12)
axis.axvline(0, color=GREY, linewidth=1)
axis.grid(axis="y", visible=False)
axis.set_title("Clues most linked to tomorrow's AQI")
axis.set_xlabel("Correlation: 1 or -1 is a strong link, 0 is none")
figure.savefig(FOLDER / "5_links_to_aqi.png", dpi=130)
plt.close(figure)

side = (np.round(data["wind_direction"] / 45) % 8).astype(int)
wind = data.groupby(side)["pm2_5"].agg(["mean", "count"]).reindex(range(8))
figure, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
axis.bar(range(8), wind["mean"], color=BLUE, width=0.6)
axis.set_xticks(range(8), [f"{name}\n{0 if pd.isna(n) else int(n)} h"
                           for name, n in zip(COMPASS, wind["count"])])
axis.grid(axis="x", visible=False)
axis.set_title("Average PM2.5 (µg/m³) by the direction the wind comes from")
figure.savefig(FOLDER / "6_wind_and_pm25.png", dpi=130)
plt.close(figure)
print(f"Dirtiest wind comes from: {COMPASS[int(wind['mean'].idxmax())]}")
print("Strongest clues for tomorrow's AQI: " + ", ".join(top.index[::-1][:5]))

print("\n===== 4. BASELINE: TOMORROW = SAME AS NOW =====")
print("Measured on the newest 20% of the data. Your models must beat these numbers.")
rows = []
for column in METRICS:
    pairs = data[[column, f"target_{column}"]].dropna()
    test = pairs.iloc[int(len(pairs) * 0.8):]
    guess, real = test[column], test[f"target_{column}"]
    error = guess - real
    spread = ((real - real.mean()) ** 2).sum()
    rows.append({"metric": column, "MAE": error.abs().mean(),
                 "RMSE": np.sqrt((error ** 2).mean()),
                 "R2": 1 - (error ** 2).sum() / spread if spread > 0 else np.nan})
baseline = pd.DataFrame(rows).round(2)
baseline.to_csv(FOLDER / "baseline.csv", index=False)
print(baseline.to_string(index=False))
rain = data["target_is_rain"].dropna()
print(f"Rainy hours in this test part: {int(rain.iloc[int(len(rain) * 0.8):].sum())}")

print("\nDONE. Open the charts in reports/eda")
