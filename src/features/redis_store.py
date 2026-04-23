"""Redis-backed online feature store. Offline source-of-truth lives as Parquet in data/."""
import json
from typing import Dict, Optional

import redis

from src.common import config


def get_client() -> redis.Redis:
    return redis.Redis(
        host=config.REDIS_HOST,
        port=config.REDIS_PORT,
        decode_responses=True,
    )


def _user_key(user_id: int) -> str:
    return f"user:{user_id}"


def _article_key(article_id: int) -> str:
    return f"article:{article_id}"


def put_user(client: redis.Redis, user_id: int, features: Dict) -> None:
    client.set(_user_key(user_id), json.dumps(features))


def put_article(client: redis.Redis, article_id: int, features: Dict) -> None:
    client.set(_article_key(article_id), json.dumps(features))


def get_user(client: redis.Redis, user_id: int) -> Optional[Dict]:
    raw = client.get(_user_key(user_id))
    return json.loads(raw) if raw else None


def get_article(client: redis.Redis, article_id: int) -> Optional[Dict]:
    raw = client.get(_article_key(article_id))
    return json.loads(raw) if raw else None


def bulk_put_users(client: redis.Redis, users: Dict[int, Dict]) -> None:
    pipe = client.pipeline()
    for uid, feats in users.items():
        pipe.set(_user_key(uid), json.dumps(feats))
    pipe.execute()


def bulk_put_articles(client: redis.Redis, articles: Dict[int, Dict]) -> None:
    pipe = client.pipeline()
    for aid, feats in articles.items():
        pipe.set(_article_key(aid), json.dumps(feats))
    pipe.execute()
