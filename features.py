"""Cleans the raw data, then builds the features and the targets."""
import numpy as np
import pandas as pd

MAX_GAP_HOURS = 6
FORECAST_HOURS = 24

# US EPA table: (lowest value, highest value, lowest AQI, highest AQI)
PM25_LEVELS = [(0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
               (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]

TARGETS = ["aqi", "temperature", "precipitation", "is_rain", "humidity",
           "uv_index", "wind_speed", "wind_u", "wind_v"]


def to_aqi(value, levels, decimals):
    """Turn a pollution amount into a US AQI number."""
    if pd.isna(value):
        return np.nan
    step = 10 ** decimals
    value = np.floor(value * step + 1e-9) / step
    for low, high, aqi_low, aqi_high in levels:
        if value <= high:
            return round((aqi_high - aqi_low) / (high - low) * (value - low) + aqi_low)
    return 500


def clean(raw):
    """Remove impossible values, then fill short gaps with the last known value."""
    data = raw.sort_values("time").reset_index(drop=True).copy()
    columns = [c for c in data.columns if c not in ("time", "sensor_count")]
    data[columns] = data[columns].astype(float)
    for column in columns:
        if column != "temperature":
            data.loc[data[column] < 0, column] = np.nan
    missing_before = data[columns].isna()
    # Only past values are used, so the model never sees the future.
    # Gaps longer than 6 hours stay empty and those rows are not used for training.
    data[columns] = data[columns].ffill(limit=MAX_GAP_HOURS)
    data["was_imputed"] = (missing_before & data[columns].notna()).any(axis=1).astype(int)
    return data


def add_features(data):
    data = data.copy()

    # AQI uses the average PM2.5 of the last 24 hours, as the US EPA does.
    # Only PM2.5 is used, because it is the pollutant we have real sensors for.
    pm25_day = data["pm2_5"].rolling(24, min_periods=18).mean()
    data["aqi"] = pm25_day.map(lambda v: to_aqi(v, PM25_LEVELS, 1))

    # 359 and 1 degrees are almost the same wind, so direction becomes two numbers
    angle = np.deg2rad(data["wind_direction"])
    data["wind_u"] = -data["wind_speed"] * np.sin(angle)
    data["wind_v"] = -data["wind_speed"] * np.cos(angle)

    data["is_rain"] = (data["precipitation"] >= 0.1).astype(float)
    data.loc[data["precipitation"].isna(), "is_rain"] = np.nan

    # Time features, in Karachi time
    local = data["time"].dt.tz_convert("Asia/Karachi")
    data["hour"] = local.dt.hour
    data["day"] = local.dt.day
    data["month"] = local.dt.month
    data["day_of_week"] = local.dt.dayofweek
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

    # Rate of change, rolling averages and yesterday's value
    for column in ["aqi", "pm2_5", "temperature", "humidity",
                   "precipitation", "uv_index", "wind_speed", "pressure"]:
        data[f"{column}_change_3h"] = data[column].diff(3)
        data[f"{column}_mean_6h"] = data[column].rolling(6).mean()
        data[f"{column}_mean_24h"] = data[column].rolling(24, min_periods=18).mean()
        data[f"{column}_lag_24h"] = data[column].shift(24)
    return data


def add_targets(data):
    """The target of each row is the real value 24 hours later."""
    data = data.copy()
    for column in TARGETS:
        data[f"target_{column}"] = data[column].shift(-FORECAST_HOURS)
    return data