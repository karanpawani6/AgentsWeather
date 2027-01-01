"""The mathematics of the Drift Agent."""
import numpy as np
import pandas as pd

CHECKED = ["aqi", "pm2_5", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
LIVE_DAYS = 7
SEASON_DAYS = 45
PSI_LIMIT = 0.25             # the usual limit for a big change
ERROR_LIMIT = 1.5            # recent error 50% above the usual exam error


def psi(old, new, parts=8):
    """Population Stability Index: 0 means both groups look the same."""
    edges = np.unique(np.quantile(old, np.linspace(0, 1, parts + 1)[1:-1]))
    share_old = np.bincount(np.searchsorted(edges, old, side="right"),
                            minlength=len(edges) + 1) / len(old)
    share_new = np.bincount(np.searchsorted(edges, new, side="right"),
                            minlength=len(edges) + 1) / len(new)
    share_old, share_new = np.clip(share_old, 0.01, None), np.clip(share_new, 0.01, None)
    return float(((share_new - share_old) * np.log(share_new / share_old)).sum())


def data_drift(data):
    """Compare the last 7 days with the same season in the training data.

    One week always differs a little from a whole season. So the limit for each
    feature is how much normal past weeks differed, and never below 0.25.
    """
    newest = data.index.max()
    border = newest - pd.Timedelta(days=LIVE_DAYS)
    distance = np.abs(data.index.day_of_year - newest.day_of_year)
    season = np.minimum(distance, 365 - distance) <= SEASON_DAYS
    past, live = data[season & (data.index <= border)], data[data.index > border]
    events = []
    for name in CHECKED:
        old, new = past[name].dropna(), live[name].dropna()
        if len(old) < 500 or len(new) < 48:
            continue
        weeks = [psi(old.to_numpy(), week.to_numpy())
                 for _, week in old.groupby(pd.Grouper(freq=f"{LIVE_DAYS}D")) if len(week) >= 120]
        limit = max(PSI_LIMIT, float(np.max(weeks)) if weeks else PSI_LIMIT)
        events.append({"metric": name, "drift_type": "data", "threshold": round(limit, 3),
                       "score": round(psi(old.to_numpy(), new.to_numpy()), 3),
                       "source": f"last {LIVE_DAYS} days against the same season"})
    return events


def model_drift(ledger, data, models, score):
    """Compare recent forecast error with the usual exam error."""
    events = []
    recent = data[data.index > data.index.max() - pd.Timedelta(days=LIVE_DAYS)]
    for metric, saved in models.items():
        outputs, guess, source = saved["outputs"], None, ""
        if not ledger.empty:
            mine = ledger[ledger["output"].isin(outputs)].sort_values("run_id")
            mine = mine.drop_duplicates(["forecast_for", "output"], keep="last")
            table = mine.pivot(index="forecast_for", columns="output", values="forecast")
            table = table.reindex(columns=outputs).dropna()
            table = table[table.index.isin(recent.index)]
            if len(table) >= 48:
                guess, source = table, "real forecasts from the ledger"
        if guess is None:
            # Until the ledger has enough history, repeat last week's forecasts
            # with the model that has never seen those days
            guess = saved["exam_model"].predict(data.tail(24 * (LIVE_DAYS + 5)))
            guess.index = guess.index + pd.Timedelta(hours=24)
            source = "last week's forecasts repeated"
        real = recent[outputs].dropna()
        hours = guess.index.intersection(real.index)
        if len(hours) < 24:
            continue
        error = score(guess.loc[hours, outputs], real.loc[hours]).set_index("metric").loc[metric, "RMSE"]
        events.append({"metric": metric, "drift_type": "model", "threshold": ERROR_LIMIT,
                       "score": round(float(error / max(saved["rmse"], 1e-9)), 3),
                       "source": f"{source}, {len(hours)} hours"})
    return events