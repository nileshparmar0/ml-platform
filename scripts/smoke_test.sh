#!/usr/bin/env bash
# Quick round-trip: health -> sample predict
set -euo pipefail

HOST="${HOST:-http://localhost:8000}"

echo "== /health =="
curl -sS "${HOST}/health" | python -m json.tool

echo
echo "== /predict =="
curl -sS -X POST "${HOST}/predict" \
    -H "Content-Type: application/json" \
    -d '{"user_id": 42, "article_ids": [100, 101, 102, 103, 104]}' \
  | python -m json.tool
