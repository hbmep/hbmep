import logging
from functools import partial
from collections import defaultdict

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def process(
    df: pd.DataFrame,
    *,
    intensity: str,
    features: list[str],
    response: list[str],
    mask_non_positive: bool = True,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    if not (
        isinstance(features, list)
        and all(isinstance(feature, str) for feature in features)
    ):
        raise TypeError(
            "features must be a list of column names. "
        )

    required = [*features, *response]
    if intensity:
        required.append(intensity)

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.copy()

    if mask_non_positive:
        non_positive = df[response] <= 0
        count = non_positive.to_numpy().sum()
        if count:
            df[response] = df[response].mask(non_positive)
            logger.info(f"Masked {count} non-positive observations")

    encoder = {}
    for feature in features:
        encoder[feature] = LabelEncoder()
        df[feature] = encoder[feature].fit_transform(df[feature])

    return df, encoder


def inverse_transform(
    df: pd.DataFrame,
    *,
    encoder: dict[str, LabelEncoder],
    features: list[str] | None = None,
) -> pd.DataFrame:
    if features is None:
        features = list(encoder)

    df = df.copy()
    for feature in features:
        df[feature] = encoder[feature].inverse_transform(df[feature])

    return df


def make_features(
    df: pd.DataFrame,
    *,
    features: list[str],
) -> pd.Series:
    if features:
        return df[features].apply(tuple, axis=1)

    return pd.Series([(0,)] * len(df), index=df.index)


def make_prediction_dataset(
    df: pd.DataFrame,
    *,
    intensity: str,
    features: list[str],
    num_points: int = 100,
    min_intensity: float | None = None,
    max_intensity: float | None = None,
    scale: str = "linear",  # "linear", "log"
) -> pd.DataFrame:
    if num_points < 1:
        raise ValueError("num_points must be positive")

    if scale not in {"linear", "log"}:
        raise ValueError(f"Unknown scale: {scale!r}")

    groups = df.groupby(make_features(df, features=features), sort=True)
    frames = []

    for combination, group in groups:
        lo = (
            group[intensity].min()
            if min_intensity is None else min_intensity
        )
        hi = (
            group[intensity].max()
            if max_intensity is None else max_intensity
        )

        if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
            raise ValueError(
                f"Invalid intensity bounds for {combination}: {lo}, {hi}"
            )

        if scale == "linear":
            grid = np.linspace(lo, hi, num_points)
        else:
            if lo <= 0:
                raise ValueError(
                    "Logarithmic spacing requires positive intensity bounds"
                )
            grid = np.geomspace(lo, hi, num_points)

        frame = pd.DataFrame({intensity: grid})
        for feature, value in zip(features, combination):
            frame[feature] = value

        frames.append(frame)

    if not frames:
        return df[[intensity, *features]].iloc[:0].copy()

    return pd.concat(frames, ignore_index=True)
