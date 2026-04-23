# ml-platform

A self-contained MLOps reference stack for news article **click-through rate (CTR) prediction** — training, versioning, serving, A/B testing, drift detection, and monitoring — running end-to-end on Docker Compose with zero cloud dependencies.

Built as an interview portfolio piece for roles that touch ads, recommendations, or ranking infra.

![dashboard](docs/dashboard.png)

## What it does

- **Trains** two XGBoost variants (champion + challenger) on a realistic synthetic news-impression dataset with feature-interaction signal.
- **Tracks** every run in MLflow — params, metrics, artifacts, reference prediction distribution.
- **Registers** both variants in the MLflow Model Registry, auto-promoted to `Production` by the training job.
- **Serves** predictions via FastAPI, loading both variants at startup and routing traffic deterministically by `hash(user_id) % 100`.
- **Looks up features** from Redis (online store) that was warmed from the same Parquet used for training (zero train/serve skew).
- **Detects drift** online: each variant maintains a rolling window of predictions and computes PSI against the training-time reference, exposed as a Prometheus gauge.
- **Orchestrates** nightly retraining with an Airflow DAG that trains both variants in parallel.
- **Monitors** everything in a provisioned Grafana dashboard: request rate, p95/p99 latency, prediction distribution, A/B split, and PSI drift (with color thresholds).

## Architecture

```
                    ┌─────────────┐
                    │   Airflow   │  (nightly DAG: train champion + challenger)
                    └──────┬──────┘
                           │
                           ▼
  Parquet ─► Training ─► MLflow ─► Model Registry
  (offline)    │           │            │
               │           ▼            │
               └────► Redis ◄───────────┘
                  (online store)        │
                                        │ load + promote
                                        ▼
                  request ──► FastAPI serving ──► response
                                   │                 ▲
                                   │ metrics         │ features (Redis)
                                   ▼                 │
                              Prometheus             │
                                   │
                                   ▼
                               Grafana  ◄── you
```

## Quickstart

Prereqs: Docker Desktop.

```bash
git clone <this-repo> ml-platform && cd ml-platform
cp .env.example .env
bash scripts/boot.sh
```

`boot.sh` builds images, starts infra, runs an initial training (both variants), and launches serving. After it finishes:

| URL | Login | What |
| --- | --- | --- |
| http://localhost:3000/d/ctr-serving | admin/admin | Grafana dashboard |
| http://localhost:5000 | — | MLflow UI |
| http://localhost:8081 | admin/admin | Airflow |
| http://localhost:9090 | — | Prometheus |
| http://localhost:8000/docs | — | FastAPI Swagger |
| http://localhost:8000/health | — | Serving health + variants |

Sample request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": 42, "article_ids": [100, 101, 102]}'
```

Response:

```json
{
  "user_id": 42,
  "variant": "challenger",
  "model_version": "1",
  "predictions": [
    {"article_id": 100, "ctr": 0.0943},
    {"article_id": 101, "ctr": 0.0801},
    {"article_id": 102, "ctr": 0.0881}
  ]
}
```

## Demo: induce drift in < 30 seconds

```bash
# Send biased traffic (same user, same 3 articles) → prediction distribution collapses
for i in $(seq 1 600); do
  curl -sS -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"user_id": 7, "article_ids": [42, 99, 123], "force_variant": "champion"}' > /dev/null
done

curl -sS http://localhost:8000/metrics | grep ctr_drift_psi
# ctr_drift_psi{variant="champion"} 5.67      ← red zone
# ctr_drift_psi{variant="challenger"} 0.03    ← unaffected
```

Open the Grafana **Drift — PSI** panel and watch the champion line cross into red (> 0.25). The `force_variant` field bypasses the A/B router so the drift hits exactly one variant.

## Key design decisions

**Shared feature schema ([src/common/features.py](src/common/features.py))** — `FEATURE_COLUMNS` is defined once and imported by both training and serving. The same `build_vector()` function constructs the XGBoost input at train time (from Parquet rows) and serve time (from Redis lookups). Impossible to get train/serve skew from feature ordering.

**Online/offline feature parity** — Training reads users/articles from Parquet, then writes the same rows into Redis via `bulk_put_users` / `bulk_put_articles`. The online store is derived from the offline source of truth, not maintained separately.

**Model registry as the source of truth** — Serving never reads model files directly. It queries `MlflowClient.get_latest_versions(stages=["Production"])` and loads via `mlflow.xgboost.load_model(uri)`. Rolling back is just promoting an older version and hitting `/reload`.

**A/B routing is deterministic** — `hash(user_id) % 100 < AB_SPLIT_PCT → champion, else challenger`. Same user always lands in the same variant across requests, which is a hard requirement for unbiased variant comparison.

**Drift detection uses a frozen reference** — At train time the val-set prediction histogram is saved as an MLflow artifact (`drift/reference_distribution.json`). Serving downloads it at model-load time. PSI is computed against that reference, not against a moving window — so PSI measures drift *from training*, which is what you actually care about.

**Per-variant everything** — Every Prometheus metric carries a `variant` label. One variant going bad doesn't pollute the other's signal. The Grafana dashboard breaks down rate, latency, score mean, and PSI by variant.

## Repo layout

```
ml-platform/
├── docker-compose.yml           # 8 services, all free and self-hosted
├── .env                         # all config (ports, A/B split, drift window)
├── requirements.txt
├── docker/
│   ├── app.Dockerfile           # shared image for training + serving
│   ├── mlflow.Dockerfile
│   ├── airflow.Dockerfile
│   └── postgres-init/           # creates airflow db in mlflow's postgres
├── src/
│   ├── common/
│   │   ├── config.py            # env-driven config, variant registry
│   │   ├── features.py          # FEATURE_COLUMNS + build_vector (shared)
│   │   └── drift.py             # PSI + reference distribution
│   ├── features/
│   │   └── redis_store.py       # online feature store
│   ├── training/
│   │   ├── generate_data.py     # synthetic news CTR with feature interactions
│   │   └── train.py             # variant-aware train + register + promote
│   └── serving/
│       ├── main.py              # FastAPI: A/B routing + drift + metrics
│       └── metrics.py           # Prometheus instrumentation
├── airflow/
│   └── dags/
│       └── retrain_ctr.py       # nightly: generate_data → train_champion ∥ train_challenger
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       └── provisioning/
│           ├── datasources/prometheus.yml
│           └── dashboards/json/ctr_serving.json
└── scripts/
    ├── boot.sh                  # one-shot: build + infra + train + serve
    └── smoke_test.sh
```

## Known limitations

- **Synthetic data.** The CTR signal is generated to be learnable, not realistic. Swap in MIND-small or Criteo to prove generalization.
- **Single-node.** Everything runs on one Docker host. No Celery executor for Airflow, no Redis Cluster, no multi-replica FastAPI. Add a reverse proxy + replicas for concurrency testing.
- **No auth on serving.** `/predict` is open. Add API keys or JWT for anything public-facing.
- **No feature-value drift.** Current PSI tracks *prediction* drift; input-feature drift would need logging serving feature vectors to a store and running a scheduled comparison job.
- **MLflow stages are deprecated.** The code uses `transition_model_version_stage` for clarity; in a real deployment migrate to model aliases (`@champion`, `@challenger`).

## Stack

| Layer | Tool |
| --- | --- |
| Dataset | Synthetic news CTR (Parquet) |
| Feature store | Redis (online) + Parquet (offline) |
| Experiment tracking | MLflow |
| Model registry | MLflow |
| Training | XGBoost |
| Serving | FastAPI + uvicorn |
| Orchestration | Airflow (LocalExecutor) |
| Metrics | Prometheus |
| Dashboarding | Grafana |
| Metadata store | Postgres |
| Packaging | Docker Compose |
