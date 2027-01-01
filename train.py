"""Training pipeline: train every model, test them on the same hours, pick the winners."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models import OUTPUTS, all_models, prepare
from store import VERSION, connect

FOLDER = Path("reports/models")
METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]


def wind_miss(guess, real):
    """Angle between the guessed and the real wind direction, 0 to 180 degrees."""
    first = np.degrees(np.arctan2(-guess["wind_u"], -guess["wind_v"]))
    second = np.degrees(np.arctan2(-real["wind_u"], -real["wind_v"]))
    return np.abs((first - second + 180) % 360 - 180)


def score(guess, real):
    rows = []
    for metric in METRICS + ["is_rain"]:
        error = guess[metric] - real[metric]
        rows.append({"metric": "rain_chance" if metric == "is_rain" else metric,
                     "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
                     "R2": 1 - (error ** 2).sum()
                     / max(((real[metric] - real[metric].mean()) ** 2).sum(), 1e-9)})
    miss = wind_miss(guess, real)
    rows.append({"metric": "wind_direction", "MAE": miss.mean(),
                 "RMSE": np.sqrt((miss ** 2).mean()), "R2": np.nan})
    return pd.DataFrame(rows)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    data = prepare(connect().get_feature_group("weather_features", version=VERSION).read())
    answers = data[[f"target_{o}" for o in OUTPUTS]].dropna()
    cut = answers.index[int(len(answers) * 0.8)]
    # The study part ends 24 hours early, because its answers lie 24 hours ahead
    study = data[data.index < cut - pd.Timedelta(hours=24)]
    print(f"\nStudy part: {study.index.min():%Y-%m-%d} to {study.index.max():%Y-%m-%d}")
    print(f"Exam part:  {cut:%Y-%m-%d} to {answers.index.max():%Y-%m-%d}\n")

    forecasts = {}
    for name, model in all_models().items():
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
    print("\nDONE. Scores saved in reports/models/scores.csv")


if __name__ == "__main__":
    main()