"""'Ask Dhuaan': a Strands agent that answers smog questions from the model's own numbers.

The language model never produces pollution figures itself. Every number comes
from a tool that reads the latest forecast, its SHAP explanation, the air-path
trace or the validation results.
"""

from __future__ import annotations

import json
from functools import lru_cache

from strands import Agent, tool
from strands.models import BedrockModel

from .. import config, storage

SYSTEM_PROMPT = """You are Dhuaan, a winter air-quality assistant for North India.
Rules:
- Use the tools for every number. Never invent or estimate PM2.5 values, percentages or fire counts.
- Say which city and date a number refers to. PM2.5 is a daily mean in µg/m³.
- When explaining a forecast, use get_explanation and name the top 2-3 factors with their contributions.
- Contributions are changes from the starting value (about today's PM2.5), not from zero.
- "Fire share" is how much fire-related features push PM2.5 above today's level, as a share of the
  forecast. It leaves out smoke already in today's reading, and it is a model estimate, not a measured
  source apportionment. Say so when asked how much comes from fires.
- Health advice stays general (limit outdoor exertion, N95 masks, keep windows closed during peaks);
  suggest a doctor for anyone with asthma, heart or lung conditions.
- Answer in 2-5 short sentences, in the user's language (English or Hindi/Hinglish).
"""


def _latest() -> dict:
    return storage.get_json("site-data/forecast/latest.json") or {}


def _city_key(city: str) -> str | None:
    cities = config.load_cities()
    c = (city or "").strip().lower()
    for key, v in cities.items():
        if c in (key, v["name"].lower()):
            return key
    return None


@tool
def list_cities() -> str:
    """List the cities Dhuaan covers."""
    return json.dumps({k: v["name"] for k, v in config.load_cities().items()})


@tool
def get_forecast(city: str) -> str:
    """Latest PM2.5 forecast for a city: current 24 h mean, and +24 h / +48 h forecasts with
    likely range and AQI band.

    Args:
        city: City name, e.g. "Delhi".
    """
    key = _city_key(city)
    doc = _latest()
    if not key or not doc:
        return json.dumps({"error": "unknown city or no forecast yet"})
    fcs = [{k: f[k] for k in ("target_date", "horizon", "pm25", "low", "high", "band")}
           | {"fire_share": f["explanation"]["fire_share"]} for f in doc["forecasts"].get(key, [])]
    return json.dumps({"city": key, "issued_at": doc["issued_at"],
                       "current_pm25_last_24h": doc["current_pm25_24h"].get(key), "forecasts": fcs})


@tool
def get_explanation(city: str, horizon: int = 1) -> str:
    """SHAP explanation of a forecast: how much each factor (fires upwind, trapped air, wind,
    humidity, recent pollution...) added to or removed from the predicted PM2.5.

    Args:
        city: City name.
        horizon: 1 for tomorrow, 2 for the day after.
    """
    key = _city_key(city)
    doc = _latest()
    f = next((x for x in doc.get("forecasts", {}).get(key or "", []) if x["horizon"] == int(horizon)), None)
    if f is None:
        return json.dumps({"error": "no forecast for that city/horizon"})
    e = f["explanation"]
    return json.dumps({"city": key, "target_date": f["target_date"], "prediction": e["prediction"],
                       "starting_value_about_today": e["base_value"], "groups": e["groups"],
                       "top_features": e["features"][:6], "fire_share": e["fire_share"]})


@tool
def trace_air(city: str) -> str:
    """Where the air arriving at a city now came from over the last 72 hours: distance travelled,
    share of time over Punjab/Haryana, number of fires it passed and typical transport time.

    Args:
        city: City name.
    """
    key = _city_key(city)
    tr = _latest().get("traces", {}).get(key or "")
    if not tr:
        return json.dumps({"error": "no trace available"})
    return json.dumps({k: tr[k] for k in ("arrival_utc", "hours_traced", "path_km",
                                         "frac_over_punjab_haryana", "fires_touched", "transport_hours")})


@tool
def get_model_accuracy() -> str:
    """How accurate the forecast was on the held-out test season, compared with baselines."""
    val = storage.get_json("site-data/validation.json") or {}
    return json.dumps({"test_season": val.get("test_season"), "metrics": val.get("metrics")})


@lru_cache(maxsize=1)
def _agent() -> Agent:
    if config.GEMINI_API_KEY:
        from strands.models.gemini import GeminiModel

        model = GeminiModel(client_args={"api_key": config.GEMINI_API_KEY, "http_options": {"timeout": 10_000}},
                            model_id=config.GEMINI_MODEL_ID,
                            params={"temperature": 0.2, "max_output_tokens": 1500})
    else:
        model = BedrockModel(model_id=config.BEDROCK_MODEL_ID, region_name=config.AWS_REGION,
                             temperature=0.2, max_tokens=600)
    # No retries: the API has 29 s to answer, and the handler falls back to the plain forecast.
    return Agent(model=model, system_prompt=SYSTEM_PROMPT, callback_handler=None, retry_strategy=None,
                 tools=[list_cities, get_forecast, get_explanation, trace_air, get_model_accuracy])


def ask(question: str, city: str | None = None) -> str:
    agent = _agent()
    agent.messages.clear()  # each question stands alone
    prompt = f"(The user is looking at {city}.) {question}" if city else question
    return str(agent(prompt)).strip()
