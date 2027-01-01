"""Connects to Hopsworks and saves tables there."""
import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()

PROJECT = "AQI_weather_Agents"
VERSION = 1


def login():
    return hopsworks.login(project=PROJECT,
                           api_key_value=os.environ["HOPSWORKS_API_KEY"].strip())


def connect():
    return login().get_feature_store()


def save_table(feature_store, name, description, table):
    """Add rows to a table. A row with the same time replaces the old one."""
    table = table.copy()
    # A simple number for each hour, used as the unique id of the row
    table.insert(0, "time_id", (table["time"].astype("datetime64[us, UTC]")
                                .astype("int64") // 3_600_000_000))
    numbers = [c for c in table.columns if c not in ("time", "time_id")]
    table[numbers] = table[numbers].astype("float64")

    group = feature_store.get_or_create_feature_group(
        name=name, version=VERSION, description=description,
        primary_key=["time_id"], event_time="time",
        time_travel_format="HUDI",      # works from both Windows and GitHub Actions
        stream=True, online_enabled=False, statistics_config=False)
    group.insert(table, wait=True)
    print(f"Saved {len(table)} rows to {name}")
    return group


def save_log(feature_store, name, description, table, keys):
    """Add rows to a log table. It may contain text as well as numbers."""
    group = feature_store.get_or_create_feature_group(
        name=name, version=VERSION, description=description,
        primary_key=keys, event_time="time", time_travel_format="HUDI",
        stream=True, online_enabled=False, statistics_config=False)
    group.insert(table, wait=True)
    print(f"Saved {len(table)} rows to {name}")
    return group