"""Checks that every service works. It never prints your keys."""
import os

import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.8607, 67.0011  # Karachi
HOPSWORKS_PROJECT = "AQI_weather_Agents"


def key(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"{name} is empty in .env")
    return value


def get_json(url, params):
    response = requests.get(url, params=params, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP status {response.status_code}")
    return response.json()


def test_openweather():
    data = get_json(
        "https://api.openweathermap.org/data/2.5/weather",
        {"lat": LAT, "lon": LON, "units": "metric",
         "appid": key("OPENWEATHER_API_KEY")},
    )
    return f"temperature {data['main']['temp']} C"


def test_aqicn():
    data = get_json("https://api.waqi.info/feed/karachi/",
                    {"token": key("AQICN_TOKEN")})
    if data["status"] != "ok":
        raise RuntimeError(data.get("data"))
    info = data["data"]
    return f"AQI {info['aqi']}, station: {info['city']['name']}, time: {info['time']['s']}"


def test_open_meteo():
    data = get_json(
        "https://api.open-meteo.com/v1/forecast",
        {"latitude": LAT, "longitude": LON, "current": "temperature_2m"},
    )
    return f"temperature {data['current']['temperature_2m']} C"


def test_groq():
    from groq import Groq

    models = Groq(api_key=key("GROQ_API_KEY")).models.list()
    return f"{len(models.data)} models available"


def test_hopsworks():
    import hopsworks

    project = hopsworks.login(project=HOPSWORKS_PROJECT,
                              api_key_value=key("HOPSWORKS_API_KEY"))
    project.get_feature_store()
    return f"connected to {project.name}"


def test_openaq():
    response = requests.get("https://api.openaq.org/v3/parameters",
                            headers={"X-API-Key": key("OPENAQ_API_KEY")}, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP status {response.status_code}")
    return "connected"


tests = {
    "OpenWeather": test_openweather,
    "AQICN": test_aqicn,
    "Open-Meteo": test_open_meteo,
    "OpenAQ": test_openaq,
    "Groq": test_groq,
    "Hopsworks": test_hopsworks,
}

results = {}
for name, test in tests.items():
    try:
        results[name] = f"OK    {test()}"
    except Exception as error:
        message = str(error)
        for secret in ("OPENWEATHER_API_KEY", "AQICN_TOKEN",
                       "HOPSWORKS_API_KEY", "GROQ_API_KEY",
                       "OPENAQ_API_KEY"):
            value = os.getenv(secret, "").strip()
            if value:
                message = message.replace(value, "***")
        results[name] = f"FAIL  {type(error).__name__}: {message[:200]}"

print("\n===== RESULTS =====")
for name, result in results.items():
    print(f"{name:12} {result}")