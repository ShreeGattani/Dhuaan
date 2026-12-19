# धुआँ Dhuaan

**See where your winter air came from. Know what's coming.**

Dhuaan traces the smog over North Indian cities back to the farm fires it passed, forecasts PM2.5 24 and 48 hours ahead, and explains every forecast with SHAP. Built for the WeMakeDevs × AWS Winter Hacks.

<!-- Add a GIF of the Time Machine here: docs/figures/time-machine.gif -->

## The problem

Every winter, PM2.5 across Delhi NCR stays in the "Very poor" to "Severe" range for weeks. AQI apps report the current number, but they cannot say **why** the air is bad or **when** the next wave will arrive. People find out once they are already breathing it.

Dhuaan is for a parent or student in Delhi NCR deciding whether tomorrow's school run, morning walk or cricket practice is safe.

## What it does

| View | What you see | How it works |
| --- | --- | --- |
| Time machine | Fires appear across Punjab, smoke drifts toward Delhi, PM2.5 climbs, day by day | NASA FIRMS fires + forward trajectories on Open-Meteo winds |
| Trace the air | Where the air over your city was 24, 48 and 72 hours ago, and the fires it passed | Backward trajectories (RK2 on a 925 hPa wind grid) |
| Forecast | PM2.5 for tomorrow and the day after, with a likely range | XGBoost on fire, weather and recent-pollution features |
| Why (SHAP) | How much each factor pushed the forecast up or down, and the share linked to fires | TreeSHAP (XGBoost `pred_contribs`; checked against `shap.TreeExplainer`) |
| Accuracy | Forecast vs measured on a winter the model never saw, against two baselines | Held-out season backtest |
| Ask + alerts | "Is 6 AM okay for a run?", answered from the model's numbers; email alerts | Strands agent on Amazon Bedrock; Amazon SNS |

## Results

<!-- Fill in after `python -m dhuaan.cli train` -->

Held-out winter: **[TEST SEASON]**, next-day daily-mean PM2.5, [N] city-days.

| Model | MAE (µg/m³) | RMSE | R² | Smog days caught (>120) |
| --- | --- | --- | --- | --- |
| Dhuaan (fires + weather) | [ ] | [ ] | [ ] | [ ] |
| Same model without fire features | [ ] | [ ] | [ ] | [ ] |
| Tomorrow = today | [ ] | [ ] | [ ] | [ ] |

![SHAP summary](docs/figures/shap_summary_h1.png)

## Architecture

![Architecture](docs/architecture.png)

**Offline (laptop or any machine):** download four or five winters of fires, winds, weather and PM2.5 → trace 72-hour back-trajectories for every city-day → build features → train XGBoost plus two baselines → validate on a held-out winter → export Time Machine files.

**Live (AWS, every hour):**

1. **EventBridge** triggers the ingest **Lambda**, which pulls the latest FIRMS fires, Open-Meteo forecast and OpenAQ readings into **S3**.
2. EventBridge triggers the forecast Lambda (a container image from **ECR** with XGBoost). It traces trajectories, builds features, forecasts +24 h/+48 h, computes TreeSHAP, and writes JSON to S3 and a record to **DynamoDB**.
3. **API Gateway** + Lambda serve the data to the website on **Amplify**, take alert sign-ups (**SNS** email subscriptions with per-user filter policies) and answer questions through a **Strands Agents** agent running on **Amazon Bedrock**.
4. A daily EventBridge rule sends SNS alerts at 18:30 IST when tomorrow is forecast "Poor" or worse.

Everything is defined in one **AWS SAM** template (`template.yaml`).

## AWS used

**AWS open source**
- **Strands Agents**: the Ask Dhuaan agent, with tools for forecast, SHAP explanation, air trace and accuracy. It answers only from those numbers.
- **AWS SAM CLI**: infrastructure as code for every function, schedule, table, topic and API.

**AWS services**: S3 (including the public OpenAQ archive on the Registry of Open Data on AWS), Lambda (container images), ECR, EventBridge Scheduler, API Gateway (HTTP API), DynamoDB, SNS, Bedrock, Amplify.

## Data sources

- Fires: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) VIIRS active fires (S-NPP, NOAA-20, NOAA-21).
- Weather and winds: [Open-Meteo](https://open-meteo.com/) historical-forecast and forecast APIs (CC BY 4.0).
- PM2.5: CPCB monitoring stations via [OpenAQ](https://openaq.org/), history read from the [OpenAQ archive on AWS](https://registry.opendata.aws/openaq/).

## Run it yourself

See [docs/SETUP.md](docs/SETUP.md). Short version:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add FIRMS and OpenAQ keys
python -m dhuaan.cli discover-stations
python -m dhuaan.cli fetch-history
python -m dhuaan.cli build-dataset
python -m dhuaan.cli train
python -m dhuaan.cli export
python -m http.server -d frontend 8000   # open http://localhost:8000
```

Tests (no network needed): `python -m pytest -q`

## Limitations

- **Satellites miss some fires.** Burning has shifted to late afternoon, after the main VIIRS passes, so fire counts are undercounts. They are used as relative signals.
- **Simplified trajectories.** Single-level (925 hPa) kinematic model: no vertical motion, mixing or deposition.
- **Sparse sensors.** Forecasts are city-level daily means, not street-level.
- **SHAP is not causal.** The "share linked to farm fires" is the model's estimated contribution of fire features, not a measured source apportionment. It is cross-checked against the trajectories.
- **Mid-December has few fires.** The Time Machine replays October to December; live smog in late December is driven mostly by trapped air and local sources, which the SHAP view shows.

## License

MIT
