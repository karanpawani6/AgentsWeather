"""Fixed safety rules for the Alert Agent, and the backup texts.

AQI uses the US EPA bands, UV the WHO bands, heat the US NWS heat index
bands, and wind the Beaufort scale. Changing a limit here changes the alerts.
"""
import numpy as np

AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]

# metric: (unit, [(limit, level 1 to 3, name), ...]) from mildest to worst
HIGH_LIMITS = {
    "aqi": ("", [(101, 1, "unhealthy for sensitive groups"), (151, 2, "unhealthy"),
                 (201, 3, "very unhealthy")]),
    "temperature": ("°C", [(38, 1, "very hot"), (41, 2, "dangerous heat"),
                           (45, 3, "extreme heat")]),
    "precipitation": ("mm per hour", [(2.5, 1, "moderate rain"), (7.6, 2, "heavy rain"),
                                      (20, 3, "very heavy rain")]),
    "humidity": ("°C feels-like", [(39.4, 1, "humid heat"), (46, 2, "dangerous humid heat"),
                                   (51.7, 3, "extreme humid heat")]),
    "uv_index": ("", [(6, 1, "high UV"), (8, 2, "very high UV"), (11, 3, "extreme UV")]),
    "wind_speed": ("m/s", [(10.8, 1, "strong wind"), (17.2, 2, "gale"), (24.5, 3, "storm wind")]),
}

ADVICE = {
    "aqi": ("Limit long outdoor activity and keep windows closed when the air is worst.",
            "People with asthma or heart disease, children and older adults should stay indoors "
            "and keep medicines close.",
            "Wear an N95 mask, take breaks indoors and avoid heavy work at the worst hours."),
    "temperature": ("Drink water often and avoid the sun in the hottest hours.",
                    "Older adults, children and people who are ill should stay in a cool place.",
                    "Work early or late, rest in the shade and drink water every 20 minutes."),
    "precipitation": ("Avoid flooded roads and allow extra travel time.",
                      "Stay indoors if possible and keep medicines and a charged phone ready.",
                      "Stop work near open drains, electric poles and wet wires."),
    "humidity": ("It will feel hotter than the temperature shows, so rest and drink water.",
                 "Stay in a cool, airy room, because humid heat makes it hard to cool down.",
                 "Take more breaks in the shade and watch for dizziness or confusion."),
    "uv_index": ("Use sunscreen, a hat and sunglasses around midday.",
                 "Children and people with sensitive skin should avoid the midday sun.",
                 "Cover your skin, wear a hat and work in the shade around midday."),
    "wind_speed": ("Secure loose objects and stay away from billboards and trees.",
                   "Stay indoors, as wind can raise dust that affects breathing.",
                   "Stop work at height and on scaffolding."),
}


def heat_index(temperature, humidity):
    """What the temperature feels like with this humidity (NWS formula), in °C."""
    t = np.asarray(temperature, dtype=float) * 9 / 5 + 32
    h = np.asarray(humidity, dtype=float)
    simple = 0.5 * (t + 61 + (t - 68) * 1.2 + h * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * h - 0.22475541 * t * h
            - 6.83783e-3 * t ** 2 - 5.481717e-2 * h ** 2 + 1.22874e-3 * t ** 2 * h
            + 8.5282e-4 * t * h ** 2 - 1.99e-6 * t ** 2 * h ** 2)
    feels = np.where((simple + t) / 2 >= 80, full, simple)
    return (feels - 32) * 5 / 9


def clock(moment):
    """3 PM on Fri 01 Jan, in Karachi time."""
    local = moment.tz_convert("Asia/Karachi")
    return f"{local.hour % 12 or 12} {'AM' if local.hour < 12 else 'PM'} on {local:%a %d %b}"


def find_alerts(forecast, station_aqi=None):
    """Check every metric of a 24 hour forecast against the fixed limits."""
    values = forecast.copy()
    values["humidity"] = heat_index(forecast["temperature"], forecast["humidity"])
    alerts = []
    for metric, (unit, limits) in HIGH_LIMITS.items():
        series = values[metric].dropna()
        if series.empty:
            continue
        peak = float(series.max())
        passed = [limit for limit in limits if peak >= limit[0]]
        source = "forecast"
        # The real sensor can show bad air that the forecast missed
        if metric == "aqi" and station_aqi is not None:
            live = [limit for limit in limits if station_aqi >= limit[0]]
            if len(live) > len(passed):
                passed, peak, source = live, float(station_aqi), "live station"
        if not passed:
            continue
        limit, level, name = passed[-1]
        if source == "forecast":
            over = series[series >= limit]
            start, end = clock(over.index.min()), clock(over.index.max())
            peak_time = clock(series.idxmax())
        else:
            start = end = peak_time = "now"
        alerts.append({"metric": metric, "level": level, "hazard": name,
                       "peak": round(peak, 1), "unit": unit, "peak_time": peak_time,
                       "starts": start, "ends": end, "source": source})
    return alerts


def backup_messages(alert):
    """Ready-made texts, used when no AI model can answer."""
    label = {"aqi": "AQI", "temperature": "Temperature", "precipitation": "Rain",
             "humidity": "Humid heat", "uv_index": "UV index",
             "wind_speed": "Wind speed"}[alert["metric"]]
    opening = (f"{label}: {alert['hazard']}, up to {alert['peak']:g} {alert['unit']}".strip()
               + f" ({alert['peak_time']}).")
    return {who: f"{opening} {advice}"
            for who, advice in zip(AUDIENCES, ADVICE[alert["metric"]])}