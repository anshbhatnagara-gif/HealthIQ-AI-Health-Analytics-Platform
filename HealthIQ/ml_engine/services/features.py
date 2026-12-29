from datetime import datetime
import math
from typing import Sequence

import numpy as np
import pandas as pd
from django.core.exceptions import ValidationError

CAUSAL_FEATURE_NAMES: tuple[str, ...] = (
    'days_since_start',
    'gap_from_prev_days',
    'hour_sin',
    'hour_cos',
    'lag_1',
    'rolling_mean_3',
)

ANOMALY_FEATURE_NAMES: tuple[str, ...] = (
    'value',
    'hour_sin',
    'hour_cos',
)


def _cyclical_hour(timestamps: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    hour_fraction = (
        timestamps.dt.hour.to_numpy(dtype=float)
        + timestamps.dt.minute.to_numpy(dtype=float) / 60.0
        + timestamps.dt.second.to_numpy(dtype=float) / 3600.0
    )
    angles = 2.0 * np.pi * (hour_fraction / 24.0)
    return np.sin(angles), np.cos(angles)


def build_causal_regression_features(
    dataset_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, str]:
    """Build strictly causal lagged/temporal features with zero future-data leakage.

    Every feature at observation i uses only timestamp t_i (known at inference time)
    and strictly past observations y_{j}, t_{j} for j < i.
    """
    if dataset_df.empty or len(dataset_df) < 2:
        raise ValidationError('At least 2 chronological observations are required for feature engineering.')

    ordered = dataset_df.sort_values('recorded_at', kind='stable').reset_index(drop=True)
    timestamps = pd.to_datetime(ordered['recorded_at'], utc=True)
    if not timestamps.is_monotonic_increasing:
        raise ValidationError('Observations must be in chronological order.')

    values = pd.to_numeric(ordered['value'], errors='coerce').astype(float)
    t0 = timestamps.iloc[0]

    days_since_start = (timestamps - t0).dt.total_seconds() / 86400.0
    gap_from_prev_days = timestamps.diff().dt.total_seconds() / 86400.0
    hour_sin, hour_cos = _cyclical_hour(timestamps)

    # Strictly lagged values: shift(1) guarantees y_i is never included in features for y_i.
    lag_1 = values.shift(1)
    rolling_mean_3 = values.shift(1).rolling(window=3, min_periods=1).mean()

    feature_frame = pd.DataFrame(
        {
            'days_since_start': days_since_start.to_numpy(dtype=float),
            'gap_from_prev_days': gap_from_prev_days.to_numpy(dtype=float),
            'hour_sin': hour_sin,
            'hour_cos': hour_cos,
            'lag_1': lag_1.to_numpy(dtype=float),
            'rolling_mean_3': rolling_mean_3.to_numpy(dtype=float),
        }
    )

    valid_rows = feature_frame.notna().all(axis=1) & np.isfinite(values.to_numpy(dtype=float))
    X = feature_frame.loc[valid_rows, list(CAUSAL_FEATURE_NAMES)].reset_index(drop=True)
    y = values.loc[valid_rows].reset_index(drop=True)
    target_timestamps = timestamps.loc[valid_rows].reset_index(drop=True)

    return X, y, target_timestamps, t0.isoformat()


def build_single_step_feature_row(
    target_ts: datetime,
    *,
    t0_ts: datetime,
    prev_ts: datetime,
    recent_values: Sequence[float],
) -> pd.DataFrame:
    """Build one causal feature row for recursive multi-step forecasting."""
    if not recent_values:
        raise ValidationError('Historical values are required for forecasting.')

    target_pd = pd.Timestamp(target_ts)
    if target_pd.tzinfo is None:
        target_pd = target_pd.tz_localize('UTC')
    else:
        target_pd = target_pd.tz_convert('UTC')

    t0_pd = pd.Timestamp(t0_ts)
    if t0_pd.tzinfo is None:
        t0_pd = t0_pd.tz_localize('UTC')
    else:
        t0_pd = t0_pd.tz_convert('UTC')

    prev_pd = pd.Timestamp(prev_ts)
    if prev_pd.tzinfo is None:
        prev_pd = prev_pd.tz_localize('UTC')
    else:
        prev_pd = prev_pd.tz_convert('UTC')

    days_since_start = (target_pd - t0_pd).total_seconds() / 86400.0
    gap_from_prev_days = max(0.0, (target_pd - prev_pd).total_seconds() / 86400.0)
    hour_fraction = target_pd.hour + target_pd.minute / 60.0 + target_pd.second / 3600.0
    angle = 2.0 * math.pi * (hour_fraction / 24.0)

    tail = [float(v) for v in recent_values[-3:]]
    lag_1 = tail[-1]
    rolling_mean_3 = sum(tail) / len(tail)

    return pd.DataFrame(
        [
            {
                'days_since_start': float(days_since_start),
                'gap_from_prev_days': float(gap_from_prev_days),
                'hour_sin': float(math.sin(angle)),
                'hour_cos': float(math.cos(angle)),
                'lag_1': float(lag_1),
                'rolling_mean_3': float(rolling_mean_3),
            }
        ],
        columns=list(CAUSAL_FEATURE_NAMES),
    )


def build_anomaly_features(dataset_df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free observation features for IsolationForest outlier detection."""
    if dataset_df.empty:
        return pd.DataFrame(columns=list(ANOMALY_FEATURE_NAMES))

    ordered = dataset_df.sort_values('recorded_at', kind='stable').reset_index(drop=True)
    timestamps = pd.to_datetime(ordered['recorded_at'], utc=True)
    hour_sin, hour_cos = _cyclical_hour(timestamps)
    values = pd.to_numeric(ordered['value'], errors='coerce').to_numpy(dtype=float)

    return pd.DataFrame(
        {
            'value': values,
            'hour_sin': hour_sin,
            'hour_cos': hour_cos,
        },
        columns=list(ANOMALY_FEATURE_NAMES),
    )
