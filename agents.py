"""The four agents, connected in one LangGraph graph.

Forecast -> Alert -> Weather Report (daily, or after a new alert) -> Drift

Run:  python agents.py
"""
import json
import os
from typing import TypedDict

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from drift import data_drift, model_drift
from llm import ask, check_numbers
from models import prepare
from registry import load_model
from rules import AUDIENCES, backup_messages, clock, find_alerts
from store import VERSION, login, read_log, save_log
from train import OUTPUTS_OF, score

REPORT_EVERY_HOURS = 23
RETRAIN_EVERY_HOURS = 24
HISTORY_DAYS = 12


class State(TypedDict, total=False):
    """What the agents share. Logs from earlier runs are loaded at the start."""
    run_id: int
    now: pd.Timestamp
    data: pd.DataFrame
    station_aqi: float
    models: dict
    ledger: pd.DataFrame
    old_alerts: pd.DataFrame
    old_reports: pd.DataFrame
    old_drift: pd.DataFrame
    forecast: pd.DataFrame
    alerts: list
    new_alert: bool
    calls: list


def times(table, *columns):
    for column in columns:
        if column in table:
            table[column] = pd.to_datetime(table[column], utc=True)
    return table


# ---------- 1. Forecast Agent ----------
def forecast_agent(state):
    print("\n[1] FORECAST AGENT")
    recent = state["data"].tail(24 * HISTORY_DAYS)
    newest = recent.index.max()
    parts = []
    for metric, saved in state["models"].items():
        guess = saved["live_model"].predict(recent)[saved["outputs"]]
        guess = guess[guess.index > newest - pd.Timedelta(hours=24)]
        parts.append(guess)
        print(f"   {metric}: {saved['model_name']}, {len(guess)} hours")
    forecast = pd.concat(parts, axis=1).sort_index()
    forecast.index = forecast.index + pd.Timedelta(hours=24)
    forecast = forecast.dropna(how="all")
    if forecast.empty:
        raise RuntimeError("No forecast could be made: recent data is missing")

    rows = []
    for metric, saved in state["models"].items():
        for output in saved["outputs"]:
            for moment, value in forecast[output].dropna().items():
                rows.append({"forecast_id": f"{state['run_id']}-{output}-{moment:%Y%m%d%H}",
                             "time": state["now"], "run_id": state["run_id"],
                             "forecast_for": moment, "metric": metric, "output": output,
                             "forecast": float(value), "model": saved["model_name"],
                             "model_version": int(saved["version"])})
    save_log(store, "forecast_ledger", "Every forecast of every run", pd.DataFrame(rows),
             ["forecast_id"], wait=False)
    return {"forecast": forecast}


# ---------- 2. Alert Agent ----------
def alert_agent(state):
    print("\n[2] ALERT AGENT")
    alerts = find_alerts(state["forecast"], state.get("station_aqi"))
    old = state["old_alerts"]
    last = {}
    if not old.empty:
        newest = old[old["run_id"] == old["run_id"].max()]
        last = {row["metric"]: row for row in newest.to_dict("records")}
    # New means: no alert for this metric last time, or a worse one now
    for alert in alerts:
        before = last.get(alert["metric"])
        alert["is_new"] = before is None or alert["level"] > before["level"]
        alert["old_text_fits"] = before is not None and all(
            before[k] == alert[k] for k in ("level", "peak", "peak_time", "source"))
    new = [a for a in alerts if a["is_new"]]
    to_write = [a for a in alerts if not a["old_text_fits"]]
    for alert in alerts:
        print(f"   {alert['metric']}: {alert['hazard']}, peak {alert['peak']:g}"
              f"{' (NEW)' if alert['is_new'] else ''}")
    if not alerts:
        print("   No hazards in the next 24 hours")

    calls, written = list(state.get("calls", [])), None
    if to_write:
        facts = json.dumps([{k: a[k] for k in ("metric", "hazard", "peak", "unit", "peak_time",
                                                "starts", "ends", "source")} for a in to_write],
                           ensure_ascii=False)

        def check(answer):
            for alert in to_write:
                for who in AUDIENCES:
                    text = answer[alert["metric"]][who]
                    if not isinstance(text, str) or not 30 <= len(text) <= 400:
                        raise ValueError(f"{alert['metric']}, {who}: missing or wrong length")
                    check_numbers(text, facts)
            return answer

        written, more = ask("alert", state["run_id"], (
            "You write official-sounding but simple safety alerts for Karachi, Pakistan.\n"
            f"Hazards found by fixed rules, in JSON: {facts}\n"
            "For each hazard write one alert for each audience: general_public, sensitive_groups "
            "(children, older adults, people with asthma or heart disease) and outdoor_workers.\n"
            "Each alert: 1 or 2 short sentences, say the hazard, when it is worst and what to do. "
            "Use only numbers and times from the JSON. Do not invent numbers. "
            "Do not give medical treatment advice.\n"
            'Answer only with JSON like {"aqi": {"general_public": "...", '
            '"sensitive_groups": "...", "outdoor_workers": "..."}}, using the metric names as keys.'),
            check)
        calls += more

    rows = []
    for alert in alerts:
        if alert.pop("old_text_fits"):
            before = last[alert["metric"]]
            texts, writer = {who: before[who] for who in AUDIENCES}, before["writer"]
        else:
            texts = written[alert["metric"]] if written else backup_messages(alert)
            writer = "AI" if written else "backup text"
        alert.update({who: texts[who] for who in AUDIENCES}, writer=writer)
        rows.append({"alert_id": f"{state['run_id']}-{alert['metric']}", "time": state["now"],
                     "run_id": state["run_id"], **alert, "is_new": int(alert["is_new"])})
    if not rows:
        # A row for "no hazard", so that the next run knows the last alert has ended
        rows = [{"alert_id": f"{state['run_id']}-none", "time": state["now"],
                 "run_id": state["run_id"], "metric": "none", "level": 0, "hazard": "none",
                 "peak": 0.0, "unit": "", "peak_time": "", "starts": "", "ends": "",
                 "source": "", "is_new": 0, **{who: "" for who in AUDIENCES}, "writer": ""}]
    save_log(store, "alerts", "Alerts of every run", pd.DataFrame(rows), ["alert_id"], wait=False)
    return {"alerts": alerts, "new_alert": bool(new), "calls": calls}


# ---------- 3. Weather Report Agent ----------
def report_needed(state):
    reports = state["old_reports"]
    late = reports.empty or (state["now"] - reports["time"].max()
                             > pd.Timedelta(hours=REPORT_EVERY_HOURS))
    if state["new_alert"] or late:
        return "report"
    print("\n[3] WEATHER REPORT AGENT: not needed in this run")
    return "drift"


def feels(celsius):
    """A fixed word for each temperature, so that the AI does not choose it."""
    for limit, word in ((12, "cold"), (18, "cool"), (25, "mild"), (32, "warm"), (38, "hot")):
        if celsius < limit:
            return word
    return "very hot"


def report_facts(state):
    table = state["forecast"]
    facts = {"city": "Karachi", "from": clock(table.index.min()), "until": clock(table.index.max())}
    names = {"aqi": ("AQI", 0), "temperature": ("temperature in °C", 0),
             "humidity": ("humidity in %", 0), "uv_index": ("UV index", 0),
             "wind_speed": ("wind speed in m/s", 1)}
    for column, (name, digits) in names.items():
        values = table[column].dropna()
        if len(values):
            facts[name] = {"lowest": round(float(values.min()), digits),
                           "highest": round(float(values.max()), digits),
                           "highest at": clock(values.idxmax())}
    low, high = table["temperature"].min(), table["temperature"].max()
    if pd.notna(low):
        facts["how it feels"] = f"{feels(low)} at the coolest time, {feels(high)} at the warmest time"
    if "is_rain" in table:
        facts["highest chance of rain in %"] = round(100 * float(table["is_rain"].max()))
    if {"wind_u", "wind_v"} <= set(table):
        angle = np.degrees(np.arctan2(-table["wind_u"].mean(), -table["wind_v"].mean())) % 360
        facts["wind mostly from"] = ["north", "northeast", "east", "southeast", "south",
                                     "southwest", "west", "northwest"][int(round(angle / 45)) % 8]
    facts["active alerts"] = [f"{a['metric']}: {a['hazard']}, worst at {a['peak_time']}"
                              for a in state["alerts"]] or ["none"]
    return facts


def backup_report(facts):
    parts = []
    for name, value in facts.items():
        if isinstance(value, dict):
            parts.append(f"{name}: {value['lowest']:g} to {value['highest']:g}, "
                         f"highest at {value['highest at']}")
    alerts = "; ".join(facts["active alerts"])
    return ("Karachi: the next 24 hours",
            ". ".join(parts) + f". Chance of rain: up to {facts.get('highest chance of rain in %', 0)}%."
            f" Active alerts: {alerts}.")


def report_agent(state):
    print("\n[3] WEATHER REPORT AGENT")
    facts = report_facts(state)
    text = json.dumps(facts, ensure_ascii=False)

    def check(answer):
        headline, body = answer["headline"].strip(), answer["report"].strip()
        if not 10 <= len(headline) <= 150 or not 200 <= len(body) <= 1800:
            raise ValueError("the headline or the report has the wrong length")
        check_numbers(headline + " " + body, text)
        return headline, body

    result, more = ask("weather_report", state["run_id"], (
        "You are a weather reporter for a Karachi news website.\n"
        f"Facts from our forecasting system, in JSON: {text}\n"
        "Write one clear news-style report of 120 to 180 words about the next 24 hours. "
        "Start with what matters most to people, then cover air quality, temperature, humidity, "
        "rain, UV and wind. Use simple English. Use only numbers and times from the JSON, and "
        "write numbers as digits. For temperature, use only the words given in 'how it feels'. "
        "The headline must agree with the facts. Do not invent causes, places or quotes.\n"
        'Answer only with JSON: {"headline": "...", "report": "..."}'), check)
    headline, body = result or backup_report(facts)
    row = {"report_id": str(state["run_id"]), "time": state["now"], "run_id": state["run_id"],
           "headline": headline, "report": body, "writer": "AI" if result else "backup text",
           "reason": "new alert" if state["new_alert"] else "daily"}
    save_log(store, "weather_reports", "News-style weather reports", pd.DataFrame([row]),
             ["report_id"], wait=False)
    print(f"   {headline}\n   {body}")
    return {"calls": state["calls"] + more}


# ---------- 4. Drift Agent ----------
def github(path, body):
    """Only works inside GitHub Actions, where GITHUB_TOKEN exists."""
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return False
    try:
        answer = requests.post(f"https://api.github.com/repos/{repo}/{path}", json=body, timeout=30,
                               headers={"Authorization": f"Bearer {token}",
                                        "Accept": "application/vnd.github+json"})
        return answer.status_code in (200, 201, 204)
    except requests.RequestException:
        return False


def drift_agent(state):
    print("\n[4] DRIFT AGENT")
    checks = (data_drift(state["data"])
              + model_drift(state["ledger"], state["data"], state["models"], score))
    for c in checks:
        c["drifted"] = int(c["score"] > c["threshold"])
        print(f"   {c['drift_type']:5} {c['metric']:15} score {c['score']:.2f}, "
              f"limit {c['threshold']:.2f} {'DRIFT' if c['drifted'] else 'ok'}")
    drifted = [c for c in checks if c["drifted"]]

    action = "none"
    if drifted:
        old = state["old_drift"]
        started = old[old["action"] == "training started"] if not old.empty else old
        if not started.empty and (state["now"] - started["time"].max()
                                  < pd.Timedelta(hours=RETRAIN_EVERY_HOURS)):
            action = "training already started in the last 24 hours"
        elif github("actions/workflows/training_pipeline.yml/dispatches", {"ref": "main"}):
            action = "training started"
            lines = "\n".join(f"- {c['metric']} ({c['drift_type']} drift): score {c['score']}, "
                              f"limit {c['threshold']}, {c['source']}" for c in drifted)
            told = github("issues", {"title": f"Drift found in {len(drifted)} check(s)",
                                     "body": f"The Drift Agent started an extra training run.\n\n{lines}"})
            print(f"   Team alert on GitHub: {'sent' if told else 'FAILED'}")
        else:
            action = "training could not be started from here"
        print(f"   Action: {action}")
    rows = [{"drift_id": f"{state['run_id']}-{c['drift_type']}-{c['metric']}",
             "time": state["now"], "run_id": state["run_id"], **c,
             "action": action if c["drifted"] else "none"} for c in checks]
    if rows:
        save_log(store, "drift_log", "Every drift check", pd.DataFrame(rows),
                 ["drift_id"], wait=False)
    return {}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("forecast_step", forecast_agent)
    graph.add_node("alert_step", alert_agent)
    graph.add_node("report_step", report_agent)
    graph.add_node("drift_step", drift_agent)
    graph.add_edge(START, "forecast_step")
    graph.add_edge("forecast_step", "alert_step")
    graph.add_conditional_edges("alert_step", report_needed,
                                {"report": "report_step", "drift": "drift_step"})
    graph.add_edge("report_step", "drift_step")
    graph.add_edge("drift_step", END)
    return graph.compile()


def main():
    global store
    now = pd.Timestamp.now(tz="UTC").floor("s")
    project = login()
    store, registry = project.get_feature_store(), project.get_model_registry()
    print("Loading data, models and the memory of earlier runs")
    data = prepare(store.get_feature_group("weather_features", version=VERSION).read())
    models = {metric: load_model(registry, metric) for metric in OUTPUTS_OF}
    missing = [metric for metric, saved in models.items() if saved is None]
    if missing:
        raise SystemExit(f"No saved model for: {', '.join(missing)}. Run train.py first.")

    station = None
    live = times(read_log(store, "live_observations"), "time")
    if not live.empty:
        live = live[live["time"] > now - pd.Timedelta(hours=3)].dropna(subset=["station_aqi"])
        if not live.empty:
            station = float(live.sort_values("time")["station_aqi"].iloc[-1])

    final = build_graph().invoke({
        "run_id": int(now.timestamp()), "now": now, "data": data, "models": models,
        "station_aqi": station, "calls": [],
        "ledger": times(read_log(store, "forecast_ledger"), "time", "forecast_for"),
        "old_alerts": times(read_log(store, "alerts"), "time"),
        "old_reports": times(read_log(store, "weather_reports"), "time"),
        "old_drift": times(read_log(store, "drift_log"), "time")})

    print("\n[5] SAVING THE CALL LOG")
    calls = pd.DataFrame(final["calls"])
    if calls.empty:
        print("   No AI calls in this run")
    else:
        save_log(store, "agent_calls", "Every AI call", calls, ["call_id"], wait=False)
        failed = calls[calls["status"] == "failed"]
        if not failed.empty:
            save_log(store, "agent_failures", "Failed AI calls", failed, ["call_id"], wait=False)
    print("\nAGENTS DONE")


if __name__ == "__main__":
    main()