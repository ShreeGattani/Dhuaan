"""Lambda behind API Gateway (HTTP API, payload v2).

GET  /data/{path+}   site JSON from S3 (meta, replay days, series, validation, latest forecast)
POST /subscribe      {"email", "city", "threshold"} -> SNS email subscription with a filter policy
POST /ask            {"question", "city"?} -> Strands agent answer
"""

from __future__ import annotations

import json
import re

from .. import config, storage

EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[a-zA-Z]{2,}$")
SAFE_PATH = re.compile(r"^[a-zA-Z0-9_\-/.]{1,120}\.json$")


def _resp(status: int, body, cache: int = 0) -> dict:
    headers = {"Content-Type": "application/json"}
    if cache:
        headers["Cache-Control"] = f"public, max-age={cache}"
    return {"statusCode": status, "headers": headers,
            "body": body if isinstance(body, str) else json.dumps(body, default=str)}


def handler(event, context):
    method = event.get("requestContext", {}).get("http", {}).get("method", "GET")
    path = event.get("rawPath", "/")
    try:
        if method == "GET" and path.startswith("/data/"):
            return _data(path[len("/data/"):])
        body = json.loads(event.get("body") or "{}")
        if method == "POST" and path == "/subscribe":
            return _subscribe(body)
        if method == "POST" and path == "/ask":
            return _ask(body)
        return _resp(404, {"error": "not found"})
    except Exception as exc:  # never leak a stack trace to the browser
        print("error:", repr(exc))
        return _resp(500, {"error": "internal error"})


def _data(rel: str) -> dict:
    if ".." in rel or not SAFE_PATH.match(rel):
        return _resp(400, {"error": "bad path"})
    raw = storage.get_bytes(f"site-data/{rel}")
    if raw is None:
        return _resp(404, {"error": "not found"})
    cache = 60 if rel.startswith("forecast/") else 3600
    return _resp(200, raw.decode("utf-8"), cache)


def _subscribe(body: dict) -> dict:
    email = str(body.get("email", "")).strip()
    city = str(body.get("city", "")).strip()
    try:
        threshold = float(body.get("threshold", 120))
    except (TypeError, ValueError):
        threshold = 120.0
    if not EMAIL.match(email) or city not in config.load_cities():
        return _resp(400, {"error": "a valid email and city are required"})
    threshold = min(max(threshold, 90.0), 400.0)
    import boto3

    policy = {"city": [city], "pm25": [{"numeric": [">=", threshold]}]}
    boto3.client("sns").subscribe(
        TopicArn=config.TOPIC_ARN, Protocol="email", Endpoint=email,
        Attributes={"FilterPolicy": json.dumps(policy)},
    )
    return _resp(200, {"ok": True, "message": "Check your inbox and confirm the subscription."})


def _ask(body: dict) -> dict:
    from ..agent.dhuaan_agent import ask

    question = str(body.get("question", "")).strip()[:500]
    if not question:
        return _resp(400, {"error": "question is required"})
    city = body.get("city")
    return _resp(200, {"answer": ask(question, city=city if isinstance(city, str) else None)})
