"""Connects to Hopsworks and saves tables there."""
import os
import time

import hopsworks
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

PROJECT = "AQI_weather_Agents"
VERSION = 1


def insert_with_retry(group, name, table, wait=True, tries=3):
    """Hopsworks save jobs sometimes fail for a moment, so try again.

    Sending the same rows twice is safe: they replace each other.
    """
    for attempt in range(1, tries + 1):
        try:
            group.insert(table, wait=wait)
            print(f"Saved {len(table)} rows to {name}")
            return
        except Exception as error:
            print(f"Saving {name} failed, try {attempt} of {tries}: {type(error).__name__}")
            if attempt == tries:
                raise
            time.sleep(45 * attempt)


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
    insert_with_retry(group, name, table)
    return group


def read_log(feature_store, name):
    """Read a log table. Returns an empty table if it does not exist yet."""
    group = feature_store.get_feature_group(name, version=VERSION)
    if group is None:
        return pd.DataFrame()
    try:
        return group.read()
    except Exception as error:      # for example, its first upload is still running
        print(f"   {name} cannot be read yet: {type(error).__name__}")
        return pd.DataFrame()


def save_log(feature_store, name, description, table, keys, wait=True):
    """Add rows to a log table. It may contain text as well as numbers."""
    group = feature_store.get_or_create_feature_group(
        name=name, version=VERSION, description=description,
        primary_key=keys, event_time="time", time_travel_format="HUDI",
        stream=True, online_enabled=False, statistics_config=False)
    insert_with_retry(group, name, table, wait)
    return group