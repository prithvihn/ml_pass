# Deploy on Render

## Repo layout (this project)

- `app/main.py` — FastAPI app
- `best_pipeline.pkl`, `label_encoder.pkl` — model artifacts in **repo root** (commit them or the service will fail at runtime)
- `requirements.txt` — dependencies
- `render.yaml` — optional Blueprint (one-click service definition)

## Option A — Blueprint from `render.yaml` (fastest)

1. Push this repo to GitHub (or GitLab / Bitbucket).
2. In [Render Dashboard](https://dashboard.render.com) → **New** → **Blueprint**.
3. Connect the repo and select it; Render detects `render.yaml`.
4. Apply — Render creates the web service with build/start commands and Python 3.12.8.

After deploy: open the service URL, then `/docs` or `POST /predict`.

## Option B — Manual Web Service

1. **New** → **Web Service** → connect repo.
2. **Runtime:** Python 3
3. **Build command:** `pip install -r requirements.txt`
4. **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. **Advanced** → add environment variable `PYTHON_VERSION` = `3.12.8` (matches training; adjust if you use another version).
6. Optional: **Health check path** → `/health`

## Smoke test

```bash
curl https://YOUR_SERVICE.onrender.com/health
curl -X POST https://YOUR_SERVICE.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"internal1":7,"internal2":15,"internal3":0,"assignment":10,"attendance":43,"study_level":"low"}'
```

## Notes

- Free tier spins down after idle; first request can be slow (cold start).
- Do not send `internal_avg` in the JSON body; the API computes it from `internal1`–`internal3`.
