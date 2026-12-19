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
    city = body.get("city") if isinstance(body.get("city"), str) else None
    try:
        return _resp(200, {"answer": ask(question, city=city)})
    except Exception as exc:  # Bedrock unavailable: give the forecast itself, clearly labelled
        print("ask error:", repr(exc))
        return _resp(200, {"answer": _plain_answer(question, city), "fallback": True})


def _plain_answer(question: str, city: str | None) -> str:
    """The forecast in fixed sentences, without a language model."""
    cities = config.load_cities()
    named = [k for k, c in cities.items() if c["name"].lower() in question.lower()]
    picked = [k for k, c in cities.items() if city and city.lower() in (k, c["name"].lower())]
    key = (named or picked or ["delhi"])[0]
    fcs = (storage.get_json("site-data/forecast/latest.json") or {}).get("forecasts", {}).get(key) or []
    if not fcs:
        return "The AI assistant is unavailable right now, and there is no forecast for this city yet."
    parts = [f"The AI assistant is unavailable right now, so here is the forecast for {cities[key]['name']}."]
    for f in fcs:
        parts.append(f"{f['target_date']}: {f['pm25']:.0f} µg/m³ ({f['band']}), likely {f['low']:.0f}–{f['high']:.0f}.")
    e = fcs[0]["explanation"]
    top = ", ".join(f"{g['group'].lower()} ({g['contribution']:+.0f})" for g in e["groups"][:3])
    parts.append(f"Biggest factors for the first day, in µg/m³ compared with today: {top}.")
    parts.append("These are daily averages, not hourly values.")
    if fcs[0]["pm25"] > 90:
        parts.append("At this level, consider moving outdoor exercise indoors.")
    return " ".join(parts)
