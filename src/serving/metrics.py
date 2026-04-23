"""Prometheus instrumentation for the serving app."""
import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram


REQUEST_COUNT = Counter(
    "ctr_requests_total",
    "Count of /predict requests",
    labelnames=("status", "variant", "model_version"),
)

REQUEST_LATENCY = Histogram(
    "ctr_request_latency_seconds",
    "End-to-end latency of /predict",
    labelnames=("variant", "model_version"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTIONS_SCORED = Counter(
    "ctr_predictions_scored_total",
    "Number of individual article scores returned",
    labelnames=("variant", "model_version"),
)

PREDICTION_SCORE = Histogram(
    "ctr_prediction_score",
    "Distribution of predicted CTR scores",
    labelnames=("variant", "model_version"),
    buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5),
)

FEATURE_LOOKUP_MISSES = Counter(
    "ctr_feature_lookup_misses_total",
    "Feature lookups that returned no row",
    labelnames=("kind",),
)

MODEL_INFO = Gauge(
    "ctr_model_info",
    "Currently loaded model per variant (value=1 when loaded)",
    labelnames=("variant", "model_name", "model_version"),
)

DRIFT_PSI = Gauge(
    "ctr_drift_psi",
    "PSI between live prediction distribution and training-time reference",
    labelnames=("variant",),
)

AB_ASSIGNMENTS = Counter(
    "ctr_ab_assignments_total",
    "Count of user assignments to each variant by the router",
    labelnames=("variant",),
)


@contextmanager
def track_latency(variant: str, model_version: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        REQUEST_LATENCY.labels(variant=variant, model_version=model_version).observe(time.perf_counter() - start)
