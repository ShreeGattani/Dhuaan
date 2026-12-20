# Setup guide

Follow the steps in order. Each one ends with a check, so you know it worked before you move on.

## 0. Before you start

| You need | Where |
| --- | --- |
| Python 3.11 or 3.12 | python.org |
| NASA FIRMS MAP_KEY (free, instant) | https://firms.modaps.eosdis.nasa.gov/api/map_key/ |
| OpenAQ API key (free) | Sign up at https://explore.openaq.org, then Settings → API key |
| AWS account with a budget alarm | AWS console → Billing → Budgets (set $10) |
| AWS CLI, SAM CLI, Docker Desktop | Needed only for step 6 |

Also complete **student verification on AWS Builder Center**. It's required for the hackathon.

## 1. Install

```bash
cd dhuaan
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then paste your two keys into .env
python -m pytest -q                # check: all tests pass (no internet needed)
```

## 2. Find the air-quality stations

```bash
python -m dhuaan.cli discover-stations
```

Check: `config/stations.json` exists and most cities list 3–8 stations. A city with 0 stations gets no forecast; delete it from `config/cities.json` if that happens.

Commit `config/stations.json`: the Lambda image needs it.

## 3. Download history

```bash
python -m dhuaan.cli fetch-history
```

This downloads October–December for 2021–2026 (fires, wind grid, city weather, PM2.5). Expect 20–60 minutes; most of the time goes on PM2.5 station files. It resumes where it stopped if you run it again.

**Short on time?** Use `HISTORY_SEASONS=2021,2022,2025,2026` for steps 3, 4 and 5 (on Windows PowerShell: `$env:HISTORY_SEASONS="2021,2022,2025,2026"` first). Keep 2021: it is the only training season with good PM2.5 coverage in all six cities, because OpenAQ has almost no CPCB data from late 2022 to early 2025.

Check: `data/raw/` has `fires`, `wind`, `cityweather` and `pm25` folders for each season.

## 4. Build the dataset

```bash
python -m dhuaan.cli build-dataset
```

Check: the log shows each season's row count, and most rows have a label. If a season has almost no labels, the PM2.5 download for it failed; rerun step 3 with `--seasons <year> --force`.

## 5. Train, validate, export

```bash
python -m dhuaan.cli train
python -m dhuaan.cli export
```

Check:
- `train` prints MAE for Dhuaan, weather-only and persistence. **These are your headline numbers** for the README and the video.
- `docs/figures/shap_summary_h1.png` exists. Put it in the README.
- `frontend/data/` now has `meta.json`, `series.json`, `validation.json` and `replay/`.

**See the website locally:**

```bash
python -m http.server -d frontend 8000
```

Open http://localhost:8000. Time machine, Trace and Accuracy should all work. Forecast stays empty until step 5b.

**5b. Optional: a live forecast on your laptop**

```bash
python -m dhuaan.cli forecast-local
```

This fills the Forecast tab and switches Trace to "right now".

## 6. Deploy to AWS

```bash
aws configure                       # region: ap-south-1 (Mumbai)
sam build                           # builds the Lambda image with Docker
sam deploy --guided --stack-name dhuaan
```

When `--guided` asks, paste your FirmsMapKey and OpenAqApiKey, and keep the other defaults.

**Bedrock model:** in the Bedrock console (ap-south-1), open **Model catalog** and check that Amazon Nova Lite is available. If the console asks you to enable access, do so. If Nova Lite isn't available in your region, copy the ID of the inference profile it shows and pass it as `BedrockModelId`.

**No Bedrock access?** New AWS accounts may be refused. Pass a Google Gemini key as `GeminiApiKey` and the same Strands agent uses Gemini instead.

After the deploy, note the outputs **ApiUrl** and **DataBucketName**, then:

```bash
./scripts/upload_to_s3.sh <DataBucketName>          # trained models + website data
sam remote invoke IngestFunction --stack-name dhuaan
sam remote invoke ForecastFunction --stack-name dhuaan
curl <ApiUrl>/data/forecast/latest.json | head -c 300
```

Check: the curl command prints JSON. The scheduled runs take over from here (ingest at :05, forecast at :20 every hour, alerts daily at 18:30 IST).

## 7. Host the website on Amplify

1. Set `API_BASE` in `frontend/config.js` to your ApiUrl and commit it.
2. In the AWS console, open Amplify → Create new app → GitHub → pick your repo. It reads `amplify.jsonc` (Amplify Gen 3) or `amplify.yml` (Amplify Hosting) and serves the `frontend/` folder.
3. Open the Amplify URL, then lock the API to it:
   ```bash
   sam deploy --parameter-overrides AllowedOrigin=https://main.xxxx.amplifyapp.com
   ```

Check: on the live site, Forecast shows today's numbers, Ask answers a question, and an alert subscription sends a confirmation email.

## 8. Before you submit

- Fill in the README results table with your real numbers.
- Add screenshots and a GIF of the Time Machine to the README.
- Replace `YOUR NAME` in `LICENSE`.
- Make sure `.env` was never committed: `git log --all -- .env` should print nothing.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FIRMS_MAP_KEY is not set` | Fill in `.env`; run commands from the repo root |
| FIRMS returns nothing for recent weeks | Normal: the code falls back from SP to NRT data automatically |
| Open-Meteo 429 errors | The free limit is 10,000 calls a day; the code backs off; wait and rerun (it resumes) |
| `config/stations.json not found` | Run step 2 |
| `sam build` fails | Start Docker Desktop |
| `sam build` says no container runtime, but Docker is running (Mac) | `export DOCKER_HOST=unix://$HOME/.docker/run/docker.sock` |
| `sam build` says `failed to export image` (Apple chip) | `sam build --use-buildkit` |
| Ask returns "internal error" | Check CloudWatch logs for ApiFunction; usually Bedrock model access or a wrong `BedrockModelId` |
| Website says "No data yet" | Run `python -m dhuaan.cli export`, or check `API_BASE` |
