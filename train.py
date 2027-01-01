"""Training pipeline, run every day.

Trains every model, tests them on the same hours, and picks a winner for each
metric. A winner replaces the saved model only if it scores better than it.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models import OUTPUTS, all_models, new_model, prepare
from registry import load_model, save_model
from store import VERSION, login, save_log

FOLDER = Path("reports/models")
METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
# The forecasts that belong to each metric
OUTPUTS_OF = {**{m: [m] for m in METRICS},
              "rain_chance": ["is_rain"], "wind_direction": ["wind_u", "wind_v"]}


def wind_miss(guess, real):
    """Angle between the guessed and the real wind direction, 0 to 180 degrees."""
    first = np.degrees(np.arctan2(-guess["wind_u"], -guess["wind_v"]))
    second = np.degrees(np.arctan2(-real["wind_u"], -real["wind_v"]))
    return np.abs((first - second + 180) % 360 - 180)


def score(guess, real):
    """MAE, RMSE and R2 of every metric found in the forecast."""
    rows = []
    for metric in METRICS + ["is_rain"]:
        if metric not in guess:
            continue
        error = guess[metric] - real[metric]
        rows.append({"metric": "rain_chance" if metric == "is_rain" else metric,
                     "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
                     "R2": 1 - (error ** 2).sum()
                     / max(((real[metric] - real[metric].mean()) ** 2).sum(), 1e-9)})
    if "wind_u" in guess and "wind_v" in guess:
        miss = wind_miss(guess, real)
        rows.append({"metric": "wind_direction", "MAE": miss.mean(),
                     "RMSE": np.sqrt((miss ** 2).mean()), "R2": np.nan})
    return pd.DataFrame(rows)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    started_at = pd.Timestamp.now(tz="UTC").floor("s")
    project = login()
    feature_store, registry = project.get_feature_store(), project.get_model_registry()
    data = prepare(feature_store.get_feature_group("weather_features", version=VERSION).read())
    answers = data[[f"target_{o}" for o in OUTPUTS]].dropna()
    cut = answers.index[int(len(answers) * 0.8)]
    # The study part ends 24 hours early, because its answers lie 24 hours ahead
    study = data[data.index < cut - pd.Timedelta(hours=24)]
    print(f"\nStudy part: {study.index.min():%Y-%m-%d} to {study.index.max():%Y-%m-%d}")
    print(f"Exam part:  {cut:%Y-%m-%d} to {answers.index.max():%Y-%m-%d}\n")

    forecasts, trained = {}, all_models()
    for name, model in trained.items():
        started = time.time()
        forecasts[name] = model.fit(study).predict(data).loc[cut:]
        print(f"  {name}: trained in {time.time() - started:.0f} seconds")

    # Every model is tested on exactly the same hours
    hours = answers.loc[cut:].index
    for forecast in forecasts.values():
        hours = hours.intersection(forecast.index)
    real = answers.loc[hours]
    real.columns = OUTPUTS
    print(f"  Tested on {len(hours)} hours")

    scores = pd.concat([score(f.loc[hours], real).assign(model=name)
                        for name, f in forecasts.items()], ignore_index=True)
    scores.to_csv(FOLDER / "scores.csv", index=False)

    table = scores.pivot(index="metric", columns="model", values="RMSE")
    table = table.loc[METRICS + ["rain_chance", "wind_direction"], list(forecasts)]
    print("\n===== RMSE OF EVERY MODEL (lower is better) =====")
    print(table.round(3).to_string())
    print("\n===== WINNERS =====")
    for metric, row in table.iterrows():
        better = 100 * (1 - row.min() / row["Baseline"]) if row["Baseline"] > 0 else 0
        r2 = scores[(scores["metric"] == metric) & (scores["model"] == row.idxmin())].iloc[0]
        print(f"  {metric:15} {row.idxmin():14} {better:5.1f}% better than baseline, "
              f"MAE {r2['MAE']:.3f}, R2 {r2['R2']:.2f}")

    print("\n===== MODEL REGISTRY =====")
    scores["won"] = 0.0
    scores["saved"] = 0.0
    for metric, row in table.iterrows():
        winner, outputs, error = row.idxmin(), OUTPUTS_OF[metric], row.min()
        current = load_model(registry, metric)
        if current:
            # Test the saved model on the same hours, so the comparison is fair
            guess = current["exam_model"].predict(data)
            same = hours.intersection(guess.index)
            old = score(guess.loc[same], real.loc[same]).set_index("metric").loc[metric, "RMSE"]
            new = score(forecasts[winner].loc[same], real.loc[same]
                        ).set_index("metric").loc[metric, "RMSE"]
            print(f"  {metric}: saved {current['model_name']} {old:.3f}, new {winner} {new:.3f}")
            better = new < old
        else:
            print(f"  {metric}: nothing saved yet")
            better = True
        mine = (scores["metric"] == metric) & (scores["model"] == winner)
        scores.loc[mine, "won"] = 1.0
        if not better:
            print("     kept the saved model")
            continue
        scores.loc[mine, "saved"] = 1.0
        result = scores[mine].iloc[0]
        save_model(registry, metric, {
            "metric": metric, "model_name": winner, "outputs": outputs,
            # exam_model has not seen the exam part, so it is used for fair tests.
            # live_model learned from all the data, so it makes the real forecasts.
            "exam_model": trained[winner].only(outputs),
            "live_model": new_model(winner, outputs).fit(data),
            "rmse": float(error), "mae": float(result["MAE"]),
            "baseline_rmse": float(row["Baseline"]),
            "trained_at": started_at.isoformat()})
        print(f"     saved {winner} as the new model")

    log = scores.copy()
    log.insert(0, "time", started_at)
    log = log.rename(columns={"MAE": "mae", "RMSE": "rmse", "R2": "r2"})
    log[["mae", "rmse", "r2"]] = log[["mae", "rmse", "r2"]].astype("float64")
    log.insert(0, "run_id", int(started_at.timestamp()))
    save_log(feature_store, "model_scores", "Exam scores of every training run", log,
             ["run_id", "metric", "model"])
    print("\nDONE. Scores saved in reports/models/scores.csv")


if __name__ == "__main__":
    main()