# CityPulse — AI-Powered Civic Decision Intelligence Platform

**Gen AI Academy APAC Edition** · Team: **MikentraBayapadedhi** (Mahesh, Mounika)
Challenge: *AI for Better Living and Smarter Communities*

CityPulse unifies civic data (311 complaints, utility sensors, transit, weather)
into one decision-intelligence layer, accelerates processing with NVIDIA RAPIDS,
and surfaces GPU-accelerated forecasts, anomaly alerts, and a natural-language
Q&A agent so city staff can make faster, better-informed decisions.

This repo is a **runnable prototype**: a synthetic civic dataset, a real
CPU/GPU-aware processing pipeline, anomaly detection, and a chat-style Q&A box,
all in one Streamlit app.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at http://localhost:8501

## Deploy to get a public link (pick one)

### Option A — Streamlit Community Cloud (fastest, free, ~5 minutes)
1. Push this folder to a public GitHub repo.
2. Go to https://share.streamlit.io → "New app" → connect the repo → pick `app.py`.
3. Click Deploy. You'll get a public URL like `https://<your-app>.streamlit.app`.

### Option B — Google Cloud Run (matches the Google Cloud stack in the pitch)
```bash
# from this folder
gcloud run deploy citypulse \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated
```
Cloud Run auto-detects the Streamlit app via buildpacks, builds it, and prints
a public `*.run.app` URL when done.

## Where the real Google Cloud / NVIDIA integrations plug in

| Stage | Prototype (this repo) | Production swap-in |
|---|---|---|
| Ingest | `generate_civic_data()` synthetic data | BigQuery query via `google-cloud-bigquery` |
| Clean & Accelerate | `try_enable_rapids()` / `run_pipeline()` | Already real — `cudf.pandas.install()` activates GPU acceleration automatically on a CUDA host, no code changes |
| Analyze & Forecast | `detect_anomalies()`, `answer_question()` | Vertex AI / Gemini API call (commented `TODO` in `answer_question()`) |
| Decide & Act | This Streamlit dashboard | Looker dashboard served from GKE |

The RAPIDS acceleration code path is genuinely functional — on a machine
with an NVIDIA GPU and RAPIDS installed, `cudf.pandas.install()` transparently
accelerates the exact same pandas code, and the app reports the measured
CPU-vs-GPU timing live.

## Files
- `app.py` — the Streamlit application
- `requirements.txt` — Python dependencies
