"""Step 9: train Ridge and Random Forest, and compare them with the baseline."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from store import VERSION, connect

FOLDER = Path("reports/models")
FOLDER.mkdir(parents=True, exist_ok=True)

METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
NOT_FEATURES = {"time", "time_id", "day"}
NEVER_NEGATIVE = {"aqi", "precipitation", "humidity", "uv_index", "wind_speed"}


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=100))


def forest():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                 max_features=0.33, n_jobs=-1, random_state=42)


def predict(model, metric, train, valid, features):
    """Learn how much the value will CHANGE in 24 hours, then add it to the value now."""
    change = train[f"target_{metric}"] - train[metric]
    model.fit(train[features], change)
    guess = valid[metric] + model.predict(valid[features])
    if metric in NEVER_NEGATIVE:
        guess = guess.clip(lower=0)
    return guess.clip(upper=100) if metric == "humidity" else guess


data = connect().get_feature_group("weather_features", version=VERSION).read()
data["time"] = pd.to_datetime(data["time"], utc=True)
data = data.sort_values("time").reset_index(drop=True)

print("\n===== CHECK: UNUSUALLY CLEAN HOURS (AQI under 45) =====")
clean_hours = data[data["aqi"] < 45]
if clean_hours.empty:
    print("None")
else:
    local_day = clean_hours["time"].dt.tz_convert("Asia/Karachi").dt.date
    print(clean_hours.groupby(local_day).agg(
        hours=("aqi", "size"), aqi=("aqi", "mean"), pm2_5=("pm2_5", "mean"),
        open_meteo_pm2_5=("om_pm2_5", "mean"), sensors=("sensor_count", "mean"),
        rain_mm=("precipitation", "sum")).round(1).to_string())

features = [c for c in data.columns
            if c not in NOT_FEATURES and not c.startswith("target_")]
data = data.dropna().reset_index(drop=True)
cut = data["time"].iloc[int(len(data) * 0.8)]
valid = data[data["time"] >= cut]
# Leave out the last 24 hours before the cut: their answers lie inside the exam part
train = data[data["time"] < cut - pd.Timedelta(hours=24)]
print("\n===== TRAINING =====")
print(f"Study part: {len(train)} rows, {train['time'].min():%Y-%m-%d} to {train['time'].max():%Y-%m-%d}")
print(f"Exam part:  {len(valid)} rows, {valid['time'].min():%Y-%m-%d} to {valid['time'].max():%Y-%m-%d}")
print(f"Clues used: {len(features)}")

rows = []
for metric in METRICS:
    real = valid[f"target_{metric}"]
    guesses = {"Baseline": valid[metric],
               "Ridge": predict(ridge(), metric, train, valid, features),
               "Random Forest": predict(forest(), metric, train, valid, features)}
    for name, guess in guesses.items():
        rows.append({"metric": metric, "model": name,
                     "MAE": mean_absolute_error(real, guess),
                     "RMSE": np.sqrt(mean_squared_error(real, guess)),
                     "R2": r2_score(real, guess)})
    print(f"  {metric}: done")

scores = pd.DataFrame(rows)
base = scores[scores["model"] == "Baseline"].set_index("metric")["RMSE"]
scores["better_than_baseline_%"] = (
    100 * (1 - scores["RMSE"] / scores["metric"].map(base))).round(1)
scores.to_csv(FOLDER / "first_scores.csv", index=False)
print("\n===== RESULTS (lower MAE and RMSE are better) =====")
print(scores.round(3).to_string(index=False))
best = scores.loc[scores.groupby("metric", sort=False)["RMSE"].idxmin()]
print("\nWinner for each metric:")
for row in best.itertuples():
    print(f"  {row.metric:14} {row.model}")

print("\n===== CHANCE OF RAIN =====")
rain_next = train["target_is_rain"].astype(int)
real = valid["target_is_rain"]
chances = {
    "Baseline (same as now)": valid["is_rain"],
    "Always the usual chance": np.full(len(valid), rain_next.mean()),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
    .fit(train[features], rain_next).predict_proba(valid[features])[:, 1],
    "Random Forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42)
    .fit(train[features], rain_next).predict_proba(valid[features])[:, 1]}
print(f"Rainy hours: {int(rain_next.sum())} in the study part, {int(real.sum())} in the exam part")
print("Brier score (0 is perfect, lower is better):")
for name, chance in chances.items():
    print(f"  {name:24} {np.mean((np.asarray(chance) - real) ** 2):.4f}")

print("\n===== WIND DIRECTION =====")


def average_miss(u, v):
    """Average angle between the guessed and the real direction, 0 to 180 degrees."""
    guess = np.degrees(np.arctan2(-u, -v))
    true = np.degrees(np.arctan2(-valid["target_wind_u"], -valid["target_wind_v"]))
    return np.abs((guess - true + 180) % 360 - 180).mean()


print(f"  Baseline       {average_miss(valid['wind_u'], valid['wind_v']):.1f} degrees off on average")
for name, make in (("Ridge", ridge), ("Random Forest", forest)):
    u, v = (predict(make(), c, train, valid, features) for c in ("wind_u", "wind_v"))
    print(f"  {name:14} {average_miss(u, v):.1f} degrees off on average")

print("\nDONE. Scores saved in reports/models/first_scores.csv")