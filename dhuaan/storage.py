"""One storage API for laptop and AWS.

If DATA_BUCKET is set, everything is read from and written to S3; otherwise to
the local `data/` folder. Tables are Parquet when pyarrow is installed and
gzip CSV otherwise, so the same code runs in tests without extra packages.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from . import config

try:
    import pyarrow  # noqa: F401

    _PARQUET = True
except ImportError:
    _PARQUET = False

_s3 = None


def _client():
    global _s3
    if _s3 is None:
        import boto3

        _s3 = boto3.client("s3")
    return _s3


def _local(key: str) -> Path:
    path = config.DATA_DIR / key
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def put_bytes(key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
    if config.DATA_BUCKET:
        _client().put_object(Bucket=config.DATA_BUCKET, Key=key, Body=data, ContentType=content_type)
    else:
        _local(key).write_bytes(data)


def get_bytes(key: str) -> bytes | None:
    if config.DATA_BUCKET:
        try:
            obj = _client().get_object(Bucket=config.DATA_BUCKET, Key=key)
        except _client().exceptions.NoSuchKey:
            return None
        return obj["Body"].read()
    path = config.DATA_DIR / key
    return path.read_bytes() if path.exists() else None


def put_json(key: str, obj) -> None:
    put_bytes(key, json.dumps(obj, separators=(",", ":"), default=str).encode(), "application/json")


def get_json(key: str):
    raw = get_bytes(key)
    return None if raw is None else json.loads(raw)


def put_table(key: str, df: pd.DataFrame) -> str:
    """Save a DataFrame under `key` (no extension). Returns the full key used."""
    buf = io.BytesIO()
    if _PARQUET:
        full = f"{key}.parquet"
        df.to_parquet(buf, index=False)
    else:
        full = f"{key}.csv.gz"
        df.to_csv(buf, index=False, compression={"method": "gzip"})
    put_bytes(full, buf.getvalue())
    return full


def get_table(key: str, parse_dates: list[str] | None = None) -> pd.DataFrame | None:
    for ext in (".parquet", ".csv.gz"):
        raw = get_bytes(key + ext)
        if raw is None:
            continue
        if ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(raw))
        else:
            df = pd.read_csv(io.BytesIO(raw), compression="gzip")
        for col in parse_dates or []:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)
        return df
    return None
