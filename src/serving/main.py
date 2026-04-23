"""FastAPI serving with A/B traffic split and online PSI drift detection."""
import hashlib
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional

import mlflow
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from mlflow.tracking import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from src.common import config
from src.common.drift import ReferenceDistribution, compute_psi
from src.common.features import (
    FEATURE_COLUMNS,
    ArticleFeatures,
    ContextFeatures,
    UserFeatures,
    article_from_dict,
    build_vector,
    user_from_dict,
)
from src.features import redis_store
from src.serving import metrics


app = FastAPI(title="News CTR Serving")


class PredictRequest(BaseModel):
    user_id: int
    article_ids: List[int]
    hour_of_day: Optional[int] = None
    day_of_week: Optional[int] = None
    force_variant: Optional[str] = None


class Prediction(BaseModel):
    article_id: int
    ctr: float


class PredictResponse(BaseModel):
    user_id: int
    variant: str
    model_version: str
    predictions: List[Prediction]


class VariantHandle:
    def __init__(self, variant: str) -> None:
        self.variant = variant
        self.booster: Optional[xgb.Booster] = None
        self.version: Optional[str] = None
        self.reference: Optional[ReferenceDistribution] = None
        self.recent_scores: Deque[float] = deque(maxlen=config.DRIFT_WINDOW)
        self.predictions_since_psi: int = 0
        self.lock = threading.Lock()

    def record_scores(self, scores: np.ndarray) -> None:
        with self.lock:
            self.recent_scores.extend(float(s) for s in scores)
            self.predictions_since_psi += len(scores)
            if self.predictions_since_psi >= config.DRIFT_REFRESH_EVERY and self.reference is not None:
                if len(self.recent_scores) >= 50:
                    psi = compute_psi(self.reference, np.fromiter(self.recent_scores, dtype=np.float64))
                    metrics.DRIFT_PSI.labels(variant=self.variant).set(psi)
                self.predictions_since_psi = 0


VARIANTS: Dict[str, VariantHandle] = {v: VariantHandle(v) for v in config.VARIANTS}


def _download_reference(client: MlflowClient, run_id: str) -> Optional[ReferenceDistribution]:
    try:
        local_dir = client.download_artifacts(run_id, "drift")
        path = Path(local_dir) / "reference_distribution.json"
        if not path.exists():
            return None
        return ReferenceDistribution.from_dict(json.loads(path.read_text()))
    except Exception as e:
        print(f"[serving] reference download failed for run {run_id}: {e}")
        return None


def _load_variant(variant: str) -> None:
    handle = VARIANTS[variant]
    model_name = config.VARIANT_MODEL_NAME[variant]

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    versions = client.get_latest_versions(model_name, stages=[config.MODEL_STAGE])
    if not versions:
        print(f"[serving] no {config.MODEL_STAGE} version of '{model_name}' — {variant} disabled")
        return
    mv = versions[0]
    uri = f"models:/{model_name}/{mv.version}"

    booster = mlflow.xgboost.load_model(uri)
    reference = _download_reference(client, mv.run_id)

    prev_version = handle.version
    handle.booster = booster
    handle.version = mv.version
    handle.reference = reference
    handle.recent_scores.clear()
    handle.predictions_since_psi = 0

    if prev_version is not None:
        metrics.MODEL_INFO.labels(variant=variant, model_name=model_name, model_version=prev_version).set(0)
    metrics.MODEL_INFO.labels(variant=variant, model_name=model_name, model_version=mv.version).set(1)
    print(f"[serving] loaded {model_name} v{mv.version} as {variant} (ref={'yes' if reference else 'no'})")


def _load_all() -> None:
    for v in config.VARIANTS:
        try:
            _load_variant(v)
        except Exception as e:
            print(f"[serving] failed loading {v}: {e}")


def _pick_variant(user_id: int, force: Optional[str]) -> str:
    if force in VARIANTS and VARIANTS[force].booster is not None:
        return force

    champ_ready = VARIANTS[config.VARIANT_CHAMPION].booster is not None
    chall_ready = VARIANTS[config.VARIANT_CHALLENGER].booster is not None
    if champ_ready and not chall_ready:
        return config.VARIANT_CHAMPION
    if chall_ready and not champ_ready:
        return config.VARIANT_CHALLENGER

    bucket = int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 100
    return config.VARIANT_CHAMPION if bucket < config.AB_SPLIT_PCT else config.VARIANT_CHALLENGER


@app.on_event("startup")
def startup() -> None:
    try:
        _load_all()
    except Exception as e:
        print(f"[serving] model load failed at startup: {e}")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if any(h.booster is not None for h in VARIANTS.values()) else "no_model",
        "ab_split_pct_champion": config.AB_SPLIT_PCT,
        "variants": {
            v: {
                "model_name": config.VARIANT_MODEL_NAME[v],
                "model_version": h.version,
                "has_reference": h.reference is not None,
            }
            for v, h in VARIANTS.items()
        },
    }


@app.post("/reload")
def reload_model() -> dict:
    _load_all()
    return {"variants": {v: h.version for v, h in VARIANTS.items()}}


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    variant = _pick_variant(req.user_id, req.force_variant)
    metrics.AB_ASSIGNMENTS.labels(variant=variant).inc()
    handle = VARIANTS[variant]
    version = handle.version or "unknown"

    with metrics.track_latency(variant, version):
        if handle.booster is None:
            metrics.REQUEST_COUNT.labels(status="no_model", variant=variant, model_version=version).inc()
            raise HTTPException(status_code=503, detail=f"variant {variant} not loaded")

        client = redis_store.get_client()
        user_raw = redis_store.get_user(client, req.user_id)
        if user_raw is None:
            metrics.FEATURE_LOOKUP_MISSES.labels(kind="user").inc()
            metrics.REQUEST_COUNT.labels(status="user_miss", variant=variant, model_version=version).inc()
            raise HTTPException(status_code=404, detail=f"unknown user_id={req.user_id}")
        user = user_from_dict(user_raw)

        now = datetime.now(timezone.utc)
        ctx = ContextFeatures(
            hour_of_day=req.hour_of_day if req.hour_of_day is not None else now.hour,
            day_of_week=req.day_of_week if req.day_of_week is not None else now.weekday(),
        )

        vectors: List[np.ndarray] = []
        resolved_article_ids: List[int] = []
        for aid in req.article_ids:
            art_raw = redis_store.get_article(client, aid)
            if art_raw is None:
                metrics.FEATURE_LOOKUP_MISSES.labels(kind="article").inc()
                continue
            article = article_from_dict(art_raw)
            vectors.append(build_vector(user, article, ctx))
            resolved_article_ids.append(aid)

        if not vectors:
            metrics.REQUEST_COUNT.labels(status="no_articles", variant=variant, model_version=version).inc()
            raise HTTPException(status_code=404, detail="no known article_ids in request")

        X = np.vstack(vectors)
        dmat = xgb.DMatrix(X, feature_names=FEATURE_COLUMNS)
        scores = handle.booster.predict(dmat)

        metrics.REQUEST_COUNT.labels(status="ok", variant=variant, model_version=version).inc()
        metrics.PREDICTIONS_SCORED.labels(variant=variant, model_version=version).inc(len(scores))
        score_hist = metrics.PREDICTION_SCORE.labels(variant=variant, model_version=version)
        for s in scores:
            score_hist.observe(float(s))

        handle.record_scores(scores)

        return PredictResponse(
            user_id=req.user_id,
            variant=variant,
            model_version=version,
            predictions=[
                Prediction(article_id=aid, ctr=float(s))
                for aid, s in zip(resolved_article_ids, scores)
            ],
        )
