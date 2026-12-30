"""Downloads raw hourly data for Karachi. All times are in UTC."""
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.8607, 67.0011
STATION = "A401143"        # University of Karachi station on AQICN
# Live PM2.5 sensors on OpenAQ with the most history (all AirGradient)
SENSORS = {13387396: "DHA", 13490916: "Climate Action Center",
           13408226: "Gulistan-e-Johar", 13533643: "G3 Engineering",
           13406434: "NED Main Campus", 13409122: "Malir Cantonment",
           13381251: "Aman Khan Kaka Khail", 13414781: "Orangi Pilot Project",
           13378900: "Gulshan-e-Iqbal", 13370571: "Agha Khan University IED"}
MIN_SENSORS = 3
PLACE = {"latitude": LAT, "longitude": LON, "timezone": "UTC"}


def get_json(url, params, tries=3):
    """Ask a website for data. Try again if it is briefly unavailable."""
    problem = "unknown"
    for attempt in range(tries):
        try:
            response = requests.get(url, params=params, timeout=60)
            if response.status_code == 200:
                return response.json()
            problem = f"HTTP status {response.status_code}"
            if response.status_code in (400, 401, 403, 404):
                break                      # trying again will not help
        except requests.RequestException as error:
            problem = type(error).__name__  # never show the URL: it holds the key
        if attempt < tries - 1:
            time.sleep(3 * 2 ** attempt)   # wait 3, 6, 12 seconds
    raise RuntimeError(f"{url} failed: {problem}")


def hourly_table(data, names):
    table = pd.DataFrame(data["hourly"])
    table["time"] = pd.to_datetime(table["time"], utc=True)
    return table.rename(columns=names)


def get_weather(start, end):
    """Weather from Open-Meteo."""
    names = {
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
        "precipitation": "precipitation",
        "surface_pressure": "pressure",
        "cloud_cover": "cloud_cover",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_direction",
    }
    data = get_json("https://historical-forecast-api.open-meteo.com/v1/forecast", {
        **PLACE, "wind_speed_unit": "ms", "hourly": ",".join(names),
        "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"})
    return hourly_table(data, names)


def get_pollution(start, end):
    """UV and model estimates of pollution, from Open-Meteo."""
    names = {"pm2_5": "om_pm2_5", "pm10": "pm10", "carbon_monoxide": "co",
             "nitrogen_dioxide": "no2", "sulphur_dioxide": "so2",
             "ozone": "o3", "uv_index": "uv_index"}
    data = get_json("https://air-quality-api.open-meteo.com/v1/air-quality", {
        **PLACE, "hourly": ",".join(names),
        "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"})
    return hourly_table(data, names)


def ask_openaq(sensor, start, end):
    """Hourly PM2.5 of one sensor. Returns None if OpenAQ cannot answer."""
    for attempt in range(3):
        try:
            response = requests.get(
                f"https://api.openaq.org/v3/sensors/{sensor}/hours",
                params={"datetime_from": f"{start:%Y-%m-%dT%H:%M:%SZ}",
                        "datetime_to": f"{end:%Y-%m-%dT%H:%M:%SZ}", "limit": 1000},
                headers={"X-API-Key": os.getenv("OPENAQ_API_KEY", "").strip()},
                timeout=60)
            if response.status_code == 200:
                return [{"time": r["period"]["datetimeFrom"]["utc"], "value": r["value"]}
                        for r in response.json()["results"]]
            if response.status_code in (401, 403):
                raise RuntimeError("OpenAQ says the key is wrong or missing")
            if response.status_code == 429:
                time.sleep(30)             # too many requests, so wait longer
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    return None


def get_city_pm25(start, end):
    """Real PM2.5 for Karachi: the middle value (median) of 10 sensors.

    One broken or badly placed sensor cannot spoil the median.
    Finished months are saved in data/cache, so a second run is quick.
    """
    this_month = pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    months = pd.date_range(start.normalize().replace(day=1), end, freq="MS")
    readings, failed = [], 0
    for sensor, place in SENSORS.items():
        count = 0
        for month in months:
            first = max(month, start)
            last = min(month + pd.offsets.MonthBegin(1), end + pd.Timedelta(hours=1))
            whole_month = first == month and f"{month:%Y-%m}" < this_month
            saved = Path(f"data/cache/openaq_{sensor}_{month:%Y%m}.json")
            if whole_month and saved.exists():
                part = json.loads(saved.read_text())
            else:
                part = ask_openaq(sensor, first, last)
                time.sleep(1.1)            # stay under the limit per minute
                if part is None:
                    failed += 1
                    continue
                if whole_month:
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_text(json.dumps(part))
            count += len(part)
            readings += [{"sensor": sensor, **row} for row in part]
        print(f"   {place}: {count} hours")
    if failed:
        print(f"   {failed} request(s) failed and were skipped")
    if not readings:
        raise RuntimeError("OpenAQ returned no data")

    table = pd.DataFrame(readings)
    table["time"] = pd.to_datetime(table["time"], utc=True).dt.floor("h")
    table["value"] = pd.to_numeric(table["value"], errors="coerce")
    table = table[table["value"].between(0, 1000)]
    table = table.drop_duplicates(["sensor", "time"])
    city = table.groupby("time")["value"].agg(pm2_5="median", sensor_count="count")
    city = city.reset_index()
    # With fewer than 3 sensors the value does not represent the city
    city.loc[city["sensor_count"] < MIN_SENSORS, "pm2_5"] = float("nan")
    return city


def get_raw_data(start, end):
    """Join weather, model pollution and real sensors into one row per hour."""
    hours = pd.DataFrame({"time": pd.date_range(start, end, freq="h")})
    for table in (get_weather(start, end), get_pollution(start, end),
                  get_city_pm25(start, end)):
        table["time"] = table["time"].astype(hours["time"].dtype)
        hours = hours.merge(table, on="time", how="left")
    hours["sensor_count"] = hours["sensor_count"].fillna(0)
    return hours


def number(value):
    """AQICN sends '-' when it has no value."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def get_openweather_now():
    params = {"lat": LAT, "lon": LON, "units": "metric",
              "appid": os.getenv("OPENWEATHER_API_KEY", "").strip()}
    weather = get_json("https://api.openweathermap.org/data/2.5/weather", params)
    air = get_json("https://api.openweathermap.org/data/2.5/air_pollution", params)["list"][0]
    return {"ow_temperature": number(weather["main"]["temp"]),
            "ow_humidity": number(weather["main"]["humidity"]),
            "ow_wind_speed": number(weather["wind"]["speed"]),
            "ow_pm2_5": number(air["components"]["pm2_5"]),
            "ow_pm10": number(air["components"]["pm10"])}


def get_station_now():
    """Real sensor at the University of Karachi, through AQICN."""
    answer = get_json(f"https://api.waqi.info/feed/{STATION}/",
                      {"token": os.getenv("AQICN_TOKEN", "").strip()})
    if answer["status"] != "ok":
        raise RuntimeError("AQICN did not return the station")
    data = answer["data"]
    age = pd.Timestamp.now(tz="UTC") - pd.to_datetime(data["time"]["iso"], utc=True)
    if age > pd.Timedelta(hours=3):
        raise RuntimeError(f"station reading is too old ({age})")
    return {"station_aqi": number(data["aqi"])}


def get_live_observations():
    """One row with what the other two sources say right now.

    If a source is down, its columns stay empty and the pipeline continues.
    """
    row = {"time": pd.Timestamp.now(tz="UTC").floor("h"),
           "ow_temperature": float("nan"), "ow_humidity": float("nan"),
           "ow_wind_speed": float("nan"), "ow_pm2_5": float("nan"),
           "ow_pm10": float("nan"), "station_aqi": float("nan")}
    for name, get_values in (("OpenWeather", get_openweather_now),
                             ("AQICN station", get_station_now)):
        try:
            row.update(get_values())
            print(f"  {name}: OK")
        except (RuntimeError, KeyError, IndexError, TypeError, ValueError) as error:
            print(f"  {name}: skipped, {type(error).__name__}: {error}")
    return pd.DataFrame([row])