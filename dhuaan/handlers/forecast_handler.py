"""Lambda: hourly forecast + SHAP (EventBridge schedule, runs after ingest)."""

from ..live import run_forecast


def handler(event, context):
    return run_forecast()
