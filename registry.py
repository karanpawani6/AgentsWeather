"""Saves and loads models in the Hopsworks Model Registry."""
import tempfile
from pathlib import Path

import joblib
from hopsworks.client.exceptions import RestAPIError

FILE = "model.joblib"


def registry_name(metric):
    return f"agentweather_{metric}"


def load_model(registry, metric):
    """The newest saved model of a metric, or None if nothing was saved yet."""
    try:
        versions = registry.get_models(registry_name(metric))
    except RestAPIError as error:
        if getattr(error.response, "status_code", None) == 404:
            return None
        raise                       # a real problem, so never overwrite anything
    if not versions:
        return None
    newest = max(versions, key=lambda model: model.version)
    saved = joblib.load(Path(newest.download()) / FILE)
    saved["version"] = newest.version
    return saved


def save_model(registry, metric, content):
    with tempfile.TemporaryDirectory() as folder:
        joblib.dump(content, Path(folder) / FILE, compress=3)
        model = registry.python.create_model(
            registry_name(metric),
            metrics={"rmse": content["rmse"], "mae": content["mae"],
                     "baseline_rmse": content["baseline_rmse"]},
            description=f"{content['model_name']}, forecasts {metric} 24 hours ahead")
        model.save(folder)