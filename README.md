# धुआँ Dhuaan

**See where your winter air came from. Know what's coming.**

**Live site: https://dhuaan.amplify.app**

Dhuaan traces the smog over North Indian cities back to the farm fires it passed, forecasts PM2.5 24 and 48 hours ahead, and explains every forecast with SHAP. Built for the WeMakeDevs × AWS Winter Hacks.

![Time machine: fires, smoke and air path on 8 November 2026](docs/figures/time-machine.png)

## The problem

Every winter, PM2.5 across Delhi NCR stays in the "Very poor" to "Severe" range for weeks. AQI apps report the current number, but they cannot say **why** the air is bad or **when** the next wave will arrive. People find out once they are already breathing it.

Dhuaan is for a parent or student in Delhi NCR deciding whether tomorrow's school run, morning walk or cricket practice is safe.

## What it does

| View | What you see | How it works |
| --- | --- | --- |
| Time machine | Fires appear across Punjab, smoke drifts toward Delhi, PM2.5 climbs, day by day | NASA FIRMS fires + forward trajectories on Open-Meteo winds |
| Trace the air | Where the air over your city was 24, 48 and 72 hours ago, and the fires it passed | Backward trajectories (RK2 on a 925 hPa wind grid) |
| Forecast | PM2.5 for tomorrow and the day after, with a likely range | XGBoost on fire, weather and recent-pollution features |
| Why (SHAP) | How much each factor pushed the forecast up or down, and how much is a push from fires | TreeSHAP (XGBoost `pred_contribs`; checked against `shap.TreeExplainer`) |
| Accuracy | Forecast vs measured on a winter the model never saw, against two baselines | Held-out season backtest |
| Ask + alerts | "Is 6 AM okay for a run?", answered from the model's numbers; email alerts | Strands agent using Google Gemini (Amazon Bedrock also supported); Amazon SNS |

## Screenshots

| Trace the air | Forecast | Accuracy |
| --- | --- | --- |
| ![Trace the air](docs/figures/trace.png) | ![Forecast](docs/figures/forecast.png) | ![Accuracy](docs/figures/accuracy.png) |

## Results

Held-out winter: **October–December 2025**, trained on 2021–2024 only. 534 city-days across six cities.

**Next-day daily-mean PM2.5 (24 h ahead)**

| Model | MAE (µg/m³) | RMSE | R² | Smog days caught (>120) |
| --- | --- | --- | --- | --- |
| Dhuaan (fires + weather) | **27.4** | **38.6** | **0.76** | **89%** |
| Same model without fire features | 29.1 | 41.2 | 0.72 | 89% |
| Tomorrow = today | 29.7 | 43.2 | 0.69 | 88% |

**Two days ahead (48 h)**

| Model | MAE (µg/m³) | RMSE | R² | Smog days caught (>120) |
| --- | --- | --- | --- | --- |
| Dhuaan (fires + weather) | **37.3** | **52.7** | **0.55** | 88% |
| Same model without fire features | 38.4 | 54.7 | 0.51 | **89%** |
| Tomorrow = today | 40.6 | 59.0 | 0.43 | 83% |

What this shows:

- **Dhuaan beats "tomorrow = today"** on average error by 7.7% at 24 h and 8.1% at 48 h.
- **Fire data helps.** Adding it cuts the average error by 5.8% at 24 h and 2.9% at 48 h.
- **A second unseen winter is closer.** On 1 October to 15 December 2026, the same test model had an MAE of 20.9 at 24 h against 20.2 for "tomorrow = today", and 28.6 against 27.0 at 48 h. It caught more smog days there (84% against 70% at 24 h), with more false alarms.

The model was revised three times after its first score on 2025: it now predicts the relative change from today's PM2.5, is trained on absolute error, and has missing mixing-height data filled in. The 2025 results prompted these changes, but each was tested on 2021–2024 before being adopted. Because 2025 was scored more than once, treat its numbers as slightly optimistic. The live model is then retrained on all seasons, 2021–2026.

![SHAP summary](docs/figures/shap_summary_h1.png)

## Architecture

![Architecture](docs/architecture.png)

**Offline (laptop or any machine):** download six winters (2021–2026) of fires, winds, weather and PM2.5 → trace 72-hour back-trajectories for every city-day → build features → train XGBoost plus two baselines → validate on a held-out winter → export Time Machine files.

**Live (AWS, every hour):**

1. **EventBridge** triggers the ingest **Lambda**, which pulls the latest FIRMS fires, Open-Meteo forecast and OpenAQ readings into **S3**.
2. EventBridge triggers the forecast Lambda (a container image from **ECR** with XGBoost). It traces trajectories, builds features, forecasts +24 h/+48 h, computes TreeSHAP, and writes JSON to S3 and a record to **DynamoDB**.
3. **API Gateway** + Lambda serve the data to the website on **Amplify**, take alert sign-ups (**SNS** email subscriptions with per-user filter policies) and answer questions through a **Strands Agents** agent running on Lambda, with Google Gemini as the language model.
4. A daily EventBridge rule sends SNS alerts at 18:30 IST when tomorrow is forecast "Poor" or worse.

Everything is defined in one **AWS SAM** template (`template.yaml`).

## AWS used

**AWS open source**
- **Strands Agents**: the Ask Dhuaan agent, with tools for forecast, SHAP explanation, air trace and accuracy. It answers only from those numbers.
- **AWS SAM CLI**: infrastructure as code for every function, schedule, table, topic and API.

**AWS services**: S3 (including the public OpenAQ archive on the Registry of Open Data on AWS), Lambda (container images), ECR, EventBridge Scheduler, API Gateway (HTTP API), DynamoDB, SNS, Amplify. Bedrock is supported but not used on the live site.

## Data sources

- Fires: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) VIIRS active fires (S-NPP, NOAA-20, NOAA-21).
- Weather and winds: [Open-Meteo](https://open-meteo.com/) historical-forecast and forecast APIs, plus ERA5 mixing height for 2021–2023 (CC BY 4.0).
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
- **Uneven training data.** OpenAQ has almost no Indian government (CPCB) station data from late 2022 to early 2025, so 2023 and 2024 cover Delhi only, from one station.
- **SHAP is not causal.** The "push from farm fires" is the model's estimate of how much fires raise PM2.5 above today's level. It leaves out smoke already in today's reading, and it is not a measured source apportionment. It is cross-checked against the trajectories.
- **Ask uses Gemini, not Bedrock.** The agent was built for Bedrock, but AWS does not give our new account model access until it has some billing history. If Gemini fails or reaches its usage limit, Ask returns the forecast in fixed sentences and says the AI assistant is unavailable.
- **Mid-December has few fires.** The Time Machine replays October to December; live smog in late December is driven mostly by trapped air and local sources, which the SHAP view shows.

## License

MIT
