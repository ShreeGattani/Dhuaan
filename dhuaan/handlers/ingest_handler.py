"""Lambda: hourly ingest (EventBridge schedule)."""

from ..live import run_ingest


def handler(event, context):
    return run_ingest()
