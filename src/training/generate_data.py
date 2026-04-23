"""Synthesize a realistic news CTR dataset.

Generates three tables:
  - users.parquet      (offline user features)
  - articles.parquet   (offline article features)
  - impressions.parquet (user x article impressions with click label)

Clicks are generated with feature interactions so a model can actually learn signal:
 - per-category device affinity
 - recency decay on click probability
 - user historical CTR as a personal baseline
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import config


RNG = np.random.default_rng(42)


def _gen_users(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": np.arange(n),
        "user_age_bucket": RNG.integers(0, config.N_AGE_BUCKETS, n),
        "user_device": RNG.integers(0, config.N_DEVICES, n),
        "user_country": RNG.integers(0, config.N_COUNTRIES, n),
        "user_historical_ctr": np.clip(RNG.normal(0.04, 0.02, n), 0.001, 0.25),
    })


def _gen_articles(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "article_id": np.arange(n),
        "article_category": RNG.integers(0, config.N_CATEGORIES, n),
        "article_word_count": RNG.integers(150, 2500, n),
        "article_hours_since_publish": RNG.exponential(12, n).clip(0, 240),
        "article_historical_ctr": np.clip(RNG.normal(0.05, 0.025, n), 0.001, 0.3),
    })


def _click_probability(df: pd.DataFrame, affinity: np.ndarray) -> np.ndarray:
    base = 0.03
    user_bias = df["user_historical_ctr"].values - 0.04
    article_bias = df["article_historical_ctr"].values - 0.05
    recency = np.exp(-df["article_hours_since_publish"].values / 48.0) * 0.04
    cat_device = affinity[df["article_category"].values, df["user_device"].values]
    hour_effect = np.where(df["hour_of_day"].isin([7, 8, 12, 18, 19, 20]).values, 0.015, 0.0)
    logits = base + user_bias + article_bias + recency + cat_device + hour_effect
    return np.clip(logits, 0.001, 0.6)


def _gen_impressions(users: pd.DataFrame, articles: pd.DataFrame, n: int) -> pd.DataFrame:
    u_idx = RNG.integers(0, len(users), n)
    a_idx = RNG.integers(0, len(articles), n)
    df = pd.DataFrame({
        "user_id": users["user_id"].values[u_idx],
        "article_id": articles["article_id"].values[a_idx],
        "hour_of_day": RNG.integers(0, 24, n),
        "day_of_week": RNG.integers(0, 7, n),
    })
    df = df.merge(users, on="user_id").merge(articles, on="article_id")

    affinity = RNG.normal(0, 0.02, (config.N_CATEGORIES, config.N_DEVICES))
    p = _click_probability(df, affinity)
    df["click"] = (RNG.random(n) < p).astype(np.int8)
    return df


def main() -> None:
    out_dir = Path(config.RAW_DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    users = _gen_users(config.N_USERS)
    articles = _gen_articles(config.N_ARTICLES)
    impressions = _gen_impressions(users, articles, config.N_IMPRESSIONS)

    users.to_parquet(out_dir / "users.parquet", index=False)
    articles.to_parquet(out_dir / "articles.parquet", index=False)
    impressions.to_parquet(out_dir / "impressions.parquet", index=False)

    print(f"users:       {len(users):>8,}  -> {out_dir/'users.parquet'}")
    print(f"articles:    {len(articles):>8,}  -> {out_dir/'articles.parquet'}")
    print(f"impressions: {len(impressions):>8,}  (ctr={impressions['click'].mean():.4f})")


if __name__ == "__main__":
    main()
