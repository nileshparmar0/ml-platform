#!/usr/bin/env bash
# One-shot: build -> start infra -> train -> launch serving.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== building images =="
docker compose build

echo "== starting infra (postgres, mlflow, redis) =="
docker compose up -d postgres mlflow redis

echo "== waiting for mlflow to be healthy =="
for i in $(seq 1 60); do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q mlflow)" 2>/dev/null || echo "starting")
  if [ "$status" = "healthy" ]; then
    echo "mlflow healthy"
    break
  fi
  sleep 2
done

echo "== running training =="
docker compose run --rm training

echo "== starting serving =="
docker compose up -d serving

echo
echo "done. try:"
echo "  MLflow UI: http://localhost:5000"
echo "  Serving:   http://localhost:8000/health"
echo "  Predict:   bash scripts/smoke_test.sh"
