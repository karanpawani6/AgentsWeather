"""Step 4: find live AQI stations near Karachi and compare the data sources.

This only looks at data. It does not save anything.
"""
import os
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.8607, 67.0011          # Karachi
BOX = "24.6,66.7,25.2,67.5"          # map area around Karachi: south,west,north,east
MAX_AGE_HOURS = 3                    # an older reading is treated as dead


def get_json(url, params):
    response = requests.get(url, params=params, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP status {response.status_code}")
    return response.json()


def age_in_hours(iso_time):
    """How many hours old is this reading?"""
    measured = datetime.fromisoformat(iso_time)
    if measured.tzinfo is None:
        measured = measured.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - measured).total_seconds() / 3600


def show_stations():
    data = get_json("https://api.waqi.info/v2/map/bounds/",
                    {"latlng": BOX, "networks": "all", "token": os.getenv("AQICN_TOKEN", "").strip()})
    if data["status"] != "ok":
        raise RuntimeError(data.get("data"))
    stations = data["data"]
    print(f"{len(stations)} station(s) found")
    for s in stations:
        try:
            age = age_in_hours(s["station"]["time"])
        except (KeyError, TypeError, ValueError):
            print(f"  ?     id {s['uid']}  no valid time  {s['station'].get('name')}")
            continue
        has_aqi = str(s["aqi"]).isdigit()
        label = "LIVE" if has_aqi and age <= MAX_AGE_HOURS else "DEAD"
        print(f"  {label}  id {s['uid']}  AQI {s['aqi']}  "
              f"{age:.1f} hours old  {s['station']['name']}")


def show_openweather():
    params = {"lat": LAT, "lon": LON, "units": "metric",
              "appid": os.getenv("OPENWEATHER_API_KEY", "").strip()}
    w = get_json("https://api.openweathermap.org/data/2.5/weather", params)
    p = get_json("https://api.openweathermap.org/data/2.5/air_pollution", params)["list"][0]
    print(f"  temperature  {w['main']['temp']} C")
    print(f"  humidity     {w['main']['humidity']} %")
    print(f"  rain (1h)    {w.get('rain', {}).get('1h', 0)} mm")
    print(f"  wind         {w['wind']['speed']} m/s from {w['wind'].get('deg')} degrees")
    print(f"  AQI (1 to 5) {p['main']['aqi']}")
    print(f"  PM2.5        {p['components']['pm2_5']}")
    print(f"  PM10         {p['components']['pm10']}")


def show_open_meteo():
    place = {"latitude": LAT, "longitude": LON}
    w = get_json("https://api.open-meteo.com/v1/forecast", {
        **place, "wind_speed_unit": "ms",
        "current": "temperature_2m,relative_humidity_2m,precipitation,"
                   "wind_speed_10m,wind_direction_10m,uv_index"})["current"]
    p = get_json("https://air-quality-api.open-meteo.com/v1/air-quality", {
        **place, "current": "us_aqi,pm2_5,pm10"})["current"]
    print(f"  temperature  {w['temperature_2m']} C")
    print(f"  humidity     {w['relative_humidity_2m']} %")
    print(f"  rain         {w['precipitation']} mm")
    print(f"  wind         {w['wind_speed_10m']} m/s from {w['wind_direction_10m']} degrees")
    print(f"  UV index     {w['uv_index']}")
    print(f"  AQI (US)     {p['us_aqi']}")
    print(f"  PM2.5        {p['pm2_5']}")
    print(f"  PM10         {p['pm10']}")


for title, show in [("AQICN STATIONS", show_stations),
                    ("OPENWEATHER NOW", show_openweather),
                    ("OPEN-METEO NOW", show_open_meteo)]:
    print(f"\n===== {title} =====")
    try:
        show()
    except Exception as error:
        # Only the error type is shown, because full messages can contain your key
        detail = error if isinstance(error, RuntimeError) else ""
        print(f"  FAIL {type(error).__name__} {detail}")
