"""Which real PM2.5 sensors near Karachi have past data on OpenAQ?"""
import os
import time

import requests
from dotenv import load_dotenv

from data_sources import LAT, LON

load_dotenv()
KEY = os.getenv("OPENAQ_API_KEY", "").strip()
if not KEY:
    raise SystemExit("OPENAQ_API_KEY is empty in .env")


def ask(path, params=None, tries=3):
    """Returns the results, or None if OpenAQ cannot answer."""
    for attempt in range(tries):
        try:
            response = requests.get(f"https://api.openaq.org/v3/{path}", params=params,
                                    headers={"X-API-Key": KEY}, timeout=60)
            if response.status_code == 200:
                return response.json()["results"]
            if response.status_code == 401:
                raise SystemExit("OpenAQ says the key is wrong (401)")
            if response.status_code == 429:
                time.sleep(30)       # too many requests, so wait longer
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def date_of(item, name):
    return ((item.get(name) or {}).get("utc") or "none")[:10]


places = ask("locations", {"coordinates": f"{LAT},{LON}", "radius": 25000, "limit": 1000})
if places is None:
    raise SystemExit("OpenAQ is not answering. Try again in a few minutes.")
print(f"{len(places)} place(s) within 25 km of central Karachi")

rows = []
for place in places:
    for sensor in place["sensors"]:
        if sensor["parameter"]["name"] == "pm25":
            # Dates of the place, used if the sensor's own details fail
            rows.append({"id": sensor["id"], "name": place["name"],
                         "provider": (place.get("provider") or {}).get("name", "?"),
                         "first": date_of(place, "datetimeFirst"),
                         "last": date_of(place, "datetimeLast"), "count": "unknown"})
print(f"{len(rows)} PM2.5 sensor(s). Reading details, please wait...")

for row in rows:
    details = ask(f"sensors/{row['id']}", tries=2)
    if details:
        info = details[0]
        row["first"] = date_of(info, "datetimeFirst")
        row["last"] = date_of(info, "datetimeLast")
        row["count"] = (info.get("coverage") or {}).get("observedCount", "unknown")
    time.sleep(1.1)                  # stay under the limit per minute

rows.sort(key=lambda r: "" if r["last"] == "none" else r["last"], reverse=True)
print("\nNewest data first:")
for r in rows:
    print(f"  sensor {r['id']}: {r['first']} to {r['last']}, "
          f"{r['count']} readings, {r['name']} ({r['provider']})")
print("DONE")