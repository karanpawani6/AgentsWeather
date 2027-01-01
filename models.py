"""The four models. Each one has fit() to learn and predict() to forecast.

predict() receives an hourly table and returns, for every hour in it,
the forecast for 24 hours later.
"""
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

HOURS_AHEAD = 24
# What every model must forecast. "is_rain" becomes the chance of rain, 0 to 1.
OUTPUTS = ["aqi", "temperature", "precipitation", "humidity", "uv_index",
           "wind_speed", "wind_u", "wind_v", "is_rain"]
NOT_FEATURES = {"time", "time_id", "day"}

# PM2.5 near zero, right after a gap, with only 4 of 10 sensors working.
# These readings are probably wrong, so the models do not learn from them.
BAD_START = pd.Timestamp("2026-03-28", tz="UTC") - pd.Timedelta(hours=5)
BAD_END = pd.Timestamp("2026-04-02", tz="UTC") - pd.Timedelta(hours=5)


def prepare(data):
    """Sort the table and give every hour a row. Missing hours become empty rows."""
    data = data.copy()
    data["time"] = pd.to_datetime(data["time"], utc=True).astype("datetime64[us, UTC]")
    data = data.drop_duplicates("time").set_index("time").sort_index()
    data = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq="h"))
    data.index.name = "time"
    data[(data.index >= BAD_START) & (data.index < BAD_END)] = np.nan
    return data


def feature_names(data):
    return [c for c in data.columns
            if c not in NOT_FEATURES and not c.startswith("target_")]


def tidy(forecast):
    """Keep every forecast possible in real life."""
    forecast = forecast.copy()
    for column in ("aqi", "precipitation", "humidity", "uv_index", "wind_speed"):
        if column in forecast:
            forecast[column] = forecast[column].clip(lower=0)
    if "humidity" in forecast:
        forecast["humidity"] = forecast["humidity"].clip(upper=100)
    if "is_rain" in forecast:
        forecast["is_rain"] = forecast["is_rain"].clip(0, 1)
    return forecast


class ClassicModel:
    """Ridge or Random Forest: one small model for each output."""

    def __init__(self, kind, outputs=OUTPUTS):
        self.kind = kind
        self.outputs = list(outputs)
        self.parts = {}

    def only(self, outputs):
        """A smaller copy that keeps just the outputs we need."""
        small = ClassicModel(self.kind, outputs)
        small.features = self.features
        small.parts = {o: self.parts[o] for o in outputs}
        return small

    def _new(self, output):
        if self.kind == "Ridge":
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)
                                 if output == "is_rain" else Ridge(alpha=100))
        if output == "is_rain":
            return RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                          n_jobs=-1, random_state=42)
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                     max_features=0.33, n_jobs=-1, random_state=42)

    def fit(self, data):
        self.features = feature_names(data)
        rows = data.dropna(subset=self.features + [f"target_{o}" for o in OUTPUTS])
        for output in self.outputs:
            answer = rows[f"target_{output}"]
            if output == "is_rain":
                answer = answer.astype(int)
            else:
                answer = answer - rows[output]      # learn the change in 24 hours
            self.parts[output] = self._new(output).fit(rows[self.features], answer)
        return self

    def predict(self, data):
        rows = data.dropna(subset=self.features)
        forecast = pd.DataFrame(index=rows.index)
        for output, part in self.parts.items():
            if output == "is_rain":
                forecast[output] = part.predict_proba(rows[self.features])[:, 1]
            else:
                forecast[output] = rows[output] + part.predict(rows[self.features])
        return tidy(forecast)


class SarimaxModel:
    """SARIMAX: follows each value's own recent past, plus daily and yearly cycles."""

    def __init__(self, outputs=OUTPUTS):
        self.outputs = list(outputs)
        self.settings = {}

    def only(self, outputs):
        small = SarimaxModel(outputs)
        small.settings = {o: self.settings[o] for o in outputs}
        return small

    @staticmethod
    def _cycles(times):
        hour = 2 * np.pi * times.hour.to_numpy() / 24
        year = 2 * np.pi * times.day_of_year.to_numpy() / 365.25
        return np.column_stack([np.ones(len(times)),
                                np.sin(hour), np.cos(hour), np.sin(2 * hour), np.cos(2 * hour),
                                np.sin(year), np.cos(year)])

    def _build(self, values, times):
        return SARIMAX(values, exog=self._cycles(times), order=(3, 0, 1),
                       enforce_stationarity=True, enforce_invertibility=True)

    def fit(self, data):
        for output in self.outputs:
            values = data[output].to_numpy(dtype=float)
            middle, size = np.nanmean(values), np.nanstd(values) or 1.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = self._build((values - middle) / size, data.index).fit(
                    disp=False, maxiter=60)
            self.settings[output] = (middle, size, np.asarray(result.params))
        return self

    def predict(self, data):
        forecast = pd.DataFrame(index=data.index)
        future = self._cycles(data.index + pd.Timedelta(hours=HOURS_AHEAD))
        for output, (middle, size, params) in self.settings.items():
            values = (data[output].to_numpy(dtype=float) - middle) / size
            result = self._build(values, data.index).filter(params)
            # Move what the model knows at each hour 24 steps into the future
            step = np.linalg.matrix_power(result.filter_results.transition[:, :, 0], HOURS_AHEAD)
            look = result.filter_results.design[:, :, 0]
            moved = (look @ step @ result.filter_results.filtered_state)[0]
            forecast[output] = (moved + future @ params[:future.shape[1]]) * size + middle
        return tidy(forecast[data[OUTPUTS].notna().all(axis=1)])


class Network(torch.nn.Module):
    def __init__(self, inputs, outputs, size=48):
        super().__init__()
        self.lstm = torch.nn.LSTM(inputs, size, batch_first=True)
        self.drop = torch.nn.Dropout(0.2)
        self.last = torch.nn.Linear(size, outputs)

    def forward(self, window):
        memory, _ = self.lstm(window)
        return self.last(self.drop(memory[:, -1]))


class LstmModel:
    """LSTM: a neural network that reads the last 48 hours in order."""

    WINDOW = 48
    INPUTS = ["aqi", "pm2_5", "om_pm2_5", "pm10", "temperature", "humidity",
              "precipitation", "is_rain", "pressure", "cloud_cover", "uv_index",
              "wind_speed", "wind_u", "wind_v", "hour_sin", "hour_cos"]

    def only(self, outputs):
        return self                     # one network makes all the forecasts

    def _windows(self, data):
        """Positions of the hours that have 48 complete hours behind them."""
        complete = data[self.INPUTS].notna().all(axis=1).astype(int)
        return np.flatnonzero(complete.rolling(self.WINDOW).sum().to_numpy() == self.WINDOW)

    def _batch(self, table, ends):
        steps = np.arange(-self.WINDOW + 1, 1)
        return torch.from_numpy(table[ends[:, None] + steps])

    def _scaled(self, data):
        return ((data[self.INPUTS] - self.middle) / self.size).to_numpy(dtype=np.float32)

    def fit(self, data, epochs=40, patience=6):
        torch.manual_seed(42)
        shuffle = np.random.default_rng(42)
        self.middle = data[self.INPUTS].mean()
        self.size = data[self.INPUTS].std().replace(0, 1)
        change = pd.DataFrame({o: data[f"target_{o}"] - data[o] for o in OUTPUTS})
        self.change_middle, self.change_size = change.mean(), change.std().replace(0, 1)
        answers = ((change - self.change_middle) / self.change_size).to_numpy(dtype=np.float32)

        table = self._scaled(data)
        ends = self._windows(data)
        ends = ends[~np.isnan(answers[ends]).any(axis=1)]
        # The newest 10% of the study part decides when to stop. It is not the exam part.
        border = ends[int(len(ends) * 0.9)]
        study, check = ends[ends < border - HOURS_AHEAD], ends[ends >= border]

        self.network = Network(len(self.INPUTS), len(OUTPUTS))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=1e-3, weight_decay=1e-2)
        measure = torch.nn.MSELoss()
        best, best_weights, waited = np.inf, None, 0
        for epoch in range(epochs):
            self.network.train()
            order = shuffle.permutation(study)
            for start in range(0, len(order), 128):
                part = order[start:start + 128]
                optimizer.zero_grad()
                loss = measure(self.network(self._batch(table, part)),
                               torch.from_numpy(answers[part]))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
            self.network.eval()
            with torch.no_grad():
                score = measure(self.network(self._batch(table, check)),
                                torch.from_numpy(answers[check])).item()
            if score < best:
                best, waited = score, 0
                best_weights = {k: v.clone() for k, v in self.network.state_dict().items()}
            else:
                waited += 1
                if waited == patience:
                    break
        self.network.load_state_dict(best_weights)
        self.epochs_used = epoch + 1
        return self

    def predict(self, data):
        ends = self._windows(data)
        if len(ends) == 0:
            return pd.DataFrame(columns=OUTPUTS, dtype=float)
        table = self._scaled(data)
        self.network.eval()
        with torch.no_grad():
            change = np.vstack([self.network(self._batch(table, part)).numpy()
                                for part in np.array_split(ends, len(ends) // 512 + 1)])
        change = change * self.change_size.to_numpy() + self.change_middle.to_numpy()
        now = data[OUTPUTS].iloc[ends]
        return tidy(now + change)


class BaselineModel:
    """The simple guess: tomorrow will be the same as now."""

    def only(self, outputs):
        return self

    def fit(self, data):
        return self

    def predict(self, data):
        return data[OUTPUTS].dropna()


def new_model(name, outputs=OUTPUTS):
    return {"Baseline": lambda: BaselineModel(),
            "SARIMAX": lambda: SarimaxModel(outputs),
            "Ridge": lambda: ClassicModel("Ridge", outputs),
            "Random Forest": lambda: ClassicModel("Random Forest", outputs),
            "LSTM": lambda: LstmModel()}[name]()


def all_models():
    return {name: new_model(name)
            for name in ("Baseline", "SARIMAX", "Ridge", "Random Forest", "LSTM")}