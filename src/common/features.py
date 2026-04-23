"""Feature schema shared between training and serving to prevent train/serve skew."""
from dataclasses import dataclass
from typing import Dict, List
import numpy as np


USER_FEATURES: List[str] = [
    "user_age_bucket",
    "user_device",
    "user_country",
    "user_historical_ctr",
]

ARTICLE_FEATURES: List[str] = [
    "article_category",
    "article_word_count",
    "article_hours_since_publish",
    "article_historical_ctr",
]

CONTEXT_FEATURES: List[str] = [
    "hour_of_day",
    "day_of_week",
]

FEATURE_COLUMNS: List[str] = USER_FEATURES + ARTICLE_FEATURES + CONTEXT_FEATURES

CATEGORICAL_FEATURES: List[str] = [
    "user_age_bucket",
    "user_device",
    "user_country",
    "article_category",
    "hour_of_day",
    "day_of_week",
]


@dataclass
class UserFeatures:
    user_age_bucket: int
    user_device: int
    user_country: int
    user_historical_ctr: float


@dataclass
class ArticleFeatures:
    article_category: int
    article_word_count: int
    article_hours_since_publish: float
    article_historical_ctr: float


@dataclass
class ContextFeatures:
    hour_of_day: int
    day_of_week: int


def build_vector(
    user: UserFeatures,
    article: ArticleFeatures,
    context: ContextFeatures,
) -> np.ndarray:
    """Construct the feature vector in canonical FEATURE_COLUMNS order."""
    values = {
        **user.__dict__,
        **article.__dict__,
        **context.__dict__,
    }
    return np.array([values[c] for c in FEATURE_COLUMNS], dtype=np.float32)


def user_from_dict(d: Dict) -> UserFeatures:
    return UserFeatures(
        user_age_bucket=int(d["user_age_bucket"]),
        user_device=int(d["user_device"]),
        user_country=int(d["user_country"]),
        user_historical_ctr=float(d["user_historical_ctr"]),
    )


def article_from_dict(d: Dict) -> ArticleFeatures:
    return ArticleFeatures(
        article_category=int(d["article_category"]),
        article_word_count=int(d["article_word_count"]),
        article_hours_since_publish=float(d["article_hours_since_publish"]),
        article_historical_ctr=float(d["article_historical_ctr"]),
    )
