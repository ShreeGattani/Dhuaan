"""Lambda: daily smog alert (EventBridge, 18:30 IST).

Publishes one SNS message per city whose next-day forecast is at least "Poor".
Each email subscription carries a filter policy (city + minimum PM2.5), so SNS
delivers a message only to the people who asked for that city and level.
"""

from __future__ import annotations

import boto3

from .. import config, storage

MIN_ALERT = 90.0  # start of "Poor"; subscribers pick their own higher threshold


def handler(event, context):
    doc = storage.get_json("site-data/forecast/latest.json")
    if not doc or not config.TOPIC_ARN:
        return {"sent": 0, "reason": "no forecast or topic"}
    sns = boto3.client("sns")
    cities = config.load_cities()
    sent = 0
    for city, fcs in doc["forecasts"].items():
        tomorrow = next((f for f in fcs if f["horizon"] == 1), None)
        if not tomorrow or tomorrow["pm25"] < MIN_ALERT:
            continue
        top = [g for g in tomorrow["explanation"]["groups"] if g["contribution"] > 0][:2]
        why = " and ".join(f"{g['group'].lower()} (+{g['contribution']:.0f})" for g in top) or "several factors"
        name = cities.get(city, {}).get("name", city)
        message = (
            f"Dhuaan smog alert for {name}, {tomorrow['target_date']}\n\n"
            f"Forecast PM2.5: {tomorrow['pm25']:.0f} µg/m³ ({tomorrow['band']}), "
            f"likely range {tomorrow['low']:.0f}–{tomorrow['high']:.0f}.\n"
            f"Main reasons: {why}.\n"
            f"Estimated push from farm fires: {100 * tomorrow['explanation']['fire_share']:.0f}% of the forecast.\n\n"
            "Consider shifting outdoor exercise, keeping windows closed in the early morning, "
            "and using a well-fitted N95 mask outdoors."
        )
        sns.publish(
            TopicArn=config.TOPIC_ARN,
            Subject=f"Smog alert: {name} PM2.5 {tomorrow['pm25']:.0f} tomorrow",
            Message=message,
            MessageAttributes={
                "city": {"DataType": "String", "StringValue": city},
                "pm25": {"DataType": "Number", "StringValue": str(round(tomorrow["pm25"]))},
            },
        )
        sent += 1
    return {"sent": sent}
