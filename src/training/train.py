"""Train a CTR model variant, log to MLflow, register, and warm Redis.

Two variants are supported:
  - champion:  shallow, faster-to-train baseline
  - challenger: deeper, slower — the A/B candidate

Each variant registers under its own model name (MODEL_NAME_CHAMPION /
MODEL_NAME_CHALLENGER) so the serving layer can load both and split traffic.
A reference prediction distribution is written as an MLflow artifact for
online drift (PSI) computation at serving time.
"""
import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.common import config
from src.common.drift import build_reference
from src.common.features import FEATURE_COLUMNS
from src.features import redis_store
from src.training import generate_data


VARIANT_PARAMS = {
    config.VARIANT_CHAMPION: {
        "params": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 5,
            "tree_method": "hist",
        },
        "num_boost_round": 200,
    },
    config.VARIANT_CHALLENGER: {
        "params": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "tree_method": "hist",
            "reg_lambda": 1.5,
        },
        "num_boost_round": 400,
    },
}


def _ensure_data() -> None:
    raw = Path(config.RAW_DATA_DIR)
    if not (raw / "impressions.parquet").exists():
        print("[data] raw parquet missing — generating synthetic dataset")
        generate_data.main()


def _warm_feature_store() -> None:
    raw = Path(config.RAW_DATA_DIR)
    users = pd.read_parquet(raw / "users.parquet")
    articles = pd.read_parquet(raw / "articles.parquet")

    client = redis_store.get_client()
    user_rows = {int(r["user_id"]): {k: r[k] for k in r.index if k != "user_id"} for _, r in users.iterrows()}
    article_rows = {int(r["article_id"]): {k: r[k] for k in r.index if k != "article_id"} for _, r in articles.iterrows()}
    redis_store.bulk_put_users(client, user_rows)
    redis_store.bulk_put_articles(client, article_rows)
    print(f"[redis] wrote {len(user_rows)} users, {len(article_rows)} articles")


def _promote_latest_to_production(model_name: str) -> None:
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        print(f"[registry] no versions for {model_name} — skipping promotion")
        return
    latest = max(versions, key=lambda v: int(v.version))
    client.transition_model_version_stage(
        name=model_name,
        version=latest.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"[registry] promoted {model_name} v{latest.version} -> Production")


def train_variant(variant: str) -> None:
    if variant not in VARIANT_PARAMS:
        raise ValueError(f"unknown variant {variant!r}")

    _ensure_data()
    _warm_feature_store()

    df = pd.read_parquet(Path(config.RAW_DATA_DIR) / "impressions.parquet")
    X = df[FEATURE_COLUMNS].values
    y = df["click"].values

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    spec = VARIANT_PARAMS[variant]
    model_name = config.VARIANT_MODEL_NAME[variant]

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=f"{variant}") as run:
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_COLUMNS)
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=FEATURE_COLUMNS)

        booster = xgb.train(
            spec["params"],
            dtrain,
            num_boost_round=spec["num_boost_round"],
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=20,
            verbose_eval=50,
        )

        val_pred = booster.predict(dval)
        metrics = {
            "val_logloss": float(log_loss(y_val, val_pred)),
            "val_auc": float(roc_auc_score(y_val, val_pred)),
            "val_mean_pred": float(np.mean(val_pred)),
            "val_ctr_actual": float(np.mean(y_val)),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
        }

        mlflow.log_params(spec["params"])
        mlflow.log_param("num_boost_round", spec["num_boost_round"])
        mlflow.log_param("best_iteration", booster.best_iteration)
        mlflow.log_param("variant", variant)
        mlflow.set_tag("variant", variant)
        mlflow.log_metrics(metrics)

        # Reference distribution of val-set predictions — used for PSI at serve time.
        reference = build_reference(val_pred, n_bins=10)
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = Path(tmp) / "reference_distribution.json"
            ref_path.write_text(json.dumps(reference.to_dict()))
            mlflow.log_artifact(str(ref_path), artifact_path="drift")

        mlflow.xgboost.log_model(
            booster,
            artifact_path="model",
            registered_model_name=model_name,
        )

        print(f"[mlflow] variant={variant} run_id={run.info.run_id}")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    _promote_latest_to_production(model_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        default="all",
        choices=("all", *config.VARIANTS),
        help="Which model variant to train (default: all)",
    )
    args = parser.parse_args()

    targets = config.VARIANTS if args.variant == "all" else (args.variant,)
    for v in targets:
        print(f"\n===== training variant: {v} =====")
        train_variant(v)


if __name__ == "__main__":
    main()
