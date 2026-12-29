from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError
from django.utils import timezone

from analytics_engine.services.records import (
    get_user_records_dataframe,
    resolve_records_dataframe,
)
from health_records.models import HealthRecord

from .constants import (
    ALGORITHM_ISOLATION_FOREST,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    MIN_OBSERVATIONS_ANOMALY,
    MIN_OBSERVATIONS_LINEAR,
    MIN_OBSERVATIONS_RANDOM_FOREST,
    SUPPORTED_ML_METRICS,
    MLMetricSpec,
)


@dataclass(frozen=True, slots=True)
class PreparedMetricDataset:
    """Owner-isolated, unit-pure, chronologically ordered ML dataset without PII or notes."""

    metric: MLMetricSpec
    dataframe: pd.DataFrame
    raw_record_count: int
    invalid_dropped_count: int
    duplicate_timestamp_count: int
    observation_count: int
    start_recorded_at: str | None
    end_recorded_at: str | None
    sufficiency: dict[str, dict[str, Any]]

    def is_sufficient_for(self, algorithm: str) -> bool:
        entry = self.sufficiency.get(algorithm)
        return bool(entry and entry.get('sufficient'))


def validate_metric_key(metric_key: str) -> MLMetricSpec:
    if not isinstance(metric_key, str) or metric_key not in SUPPORTED_ML_METRICS:
        supported = ', '.join(SUPPORTED_ML_METRICS.keys())
        raise ValidationError(
            f'Unsupported metric "{metric_key}". Supported metrics: {supported}.'
        )
    return SUPPORTED_ML_METRICS[metric_key]


def _sufficiency_entry(available: int, required: int, label: str) -> dict[str, Any]:
    sufficient = available >= required
    missing = max(0, required - available)
    if sufficient:
        reason = f'Sufficient observations ({available} available, minimum {required} required).'
    else:
        reason = (
            f'Insufficient data for {label}: {available} cleaned observation(s) available, '
            f'minimum {required} required ({missing} more needed).'
        )
    return {
        'sufficient': sufficient,
        'available': available,
        'required': required,
        'missing': missing,
        'reason': reason,
    }


def build_sufficiency_summary(observation_count: int) -> dict[str, dict[str, Any]]:
    return {
        ALGORITHM_LINEAR_REGRESSION: _sufficiency_entry(
            observation_count,
            MIN_OBSERVATIONS_LINEAR,
            'Linear Regression baseline',
        ),
        ALGORITHM_RANDOM_FOREST: _sufficiency_entry(
            observation_count,
            MIN_OBSERVATIONS_RANDOM_FOREST,
            'Random Forest Regressor',
        ),
        ALGORITHM_ISOLATION_FOREST: _sufficiency_entry(
            observation_count,
            MIN_OBSERVATIONS_ANOMALY,
            'Isolation Forest anomaly detection',
        ),
    }


def prepare_metric_dataset(
    user: AbstractBaseUser,
    metric_key: str,
    *,
    dataframe: pd.DataFrame | None = None,
) -> PreparedMetricDataset:
    """Prepare a strictly owner-scoped, unit-pure, chronological dataset for one metric.

    Notes, user identifiers, and personal metadata are never loaded into ML features.
    Duplicate timestamps are averaged deterministically so train/test splits cannot
    leak identical timestamps across split boundaries.
    """
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to prepare ML datasets.')

    spec = validate_metric_key(metric_key)
    source_df = resolve_records_dataframe(
        user,
        record_type=spec.record_type,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )

    unit_df = source_df.loc[
        (source_df['record_type'] == spec.record_type)
        & (source_df['unit'] == spec.unit)
    ].copy()

    raw_record_count = len(unit_df)
    if raw_record_count == 0:
        empty_df = pd.DataFrame(columns=['recorded_at', 'value', 'source_count'])
        return PreparedMetricDataset(
            metric=spec,
            dataframe=empty_df,
            raw_record_count=0,
            invalid_dropped_count=0,
            duplicate_timestamp_count=0,
            observation_count=0,
            start_recorded_at=None,
            end_recorded_at=None,
            sufficiency=build_sufficiency_summary(0),
        )

    now_utc = pd.Timestamp(timezone.now()).tz_convert('UTC')
    recorded_at = pd.to_datetime(unit_df['recorded_at'], errors='coerce', utc=True)
    valid_ts = recorded_at.notna() & (recorded_at <= now_utc)

    values = pd.to_numeric(unit_df[spec.value_column], errors='coerce').to_numpy(
        dtype=float
    )
    valid_val = np.isfinite(values)
    if spec.min_inclusive:
        valid_val &= values >= spec.valid_min
    else:
        valid_val &= values > spec.valid_min
    valid_val &= values <= spec.valid_max

    if spec.record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        systolic = pd.to_numeric(unit_df['systolic'], errors='coerce').to_numpy(
            dtype=float
        )
        diastolic = pd.to_numeric(unit_df['diastolic'], errors='coerce').to_numpy(
            dtype=float
        )
        valid_val &= (
            np.isfinite(systolic)
            & np.isfinite(diastolic)
            & (diastolic >= 1.0)
            & (systolic <= 500.0)
            & (diastolic <= 400.0)
            & (systolic > diastolic)
        )

    valid_mask = valid_ts.to_numpy(dtype=bool) & valid_val
    invalid_dropped_count = int(raw_record_count - int(np.sum(valid_mask)))

    clean_df = pd.DataFrame(
        {
            'recorded_at': recorded_at.loc[valid_mask].reset_index(drop=True),
            'value': values[valid_mask].astype(float),
        }
    )

    if clean_df.empty:
        empty_df = pd.DataFrame(columns=['recorded_at', 'value', 'source_count'])
        return PreparedMetricDataset(
            metric=spec,
            dataframe=empty_df,
            raw_record_count=raw_record_count,
            invalid_dropped_count=invalid_dropped_count,
            duplicate_timestamp_count=0,
            observation_count=0,
            start_recorded_at=None,
            end_recorded_at=None,
            sufficiency=build_sufficiency_summary(0),
        )

    grouped = (
        clean_df.groupby('recorded_at', sort=True, as_index=False)
        .agg(
            value=('value', 'mean'),
            source_count=('value', 'size'),
        )
        .sort_values('recorded_at', kind='stable')
        .reset_index(drop=True)
    )

    duplicate_timestamp_count = int((grouped['source_count'] > 1).sum())
    observation_count = len(grouped)

    return PreparedMetricDataset(
        metric=spec,
        dataframe=grouped,
        raw_record_count=raw_record_count,
        invalid_dropped_count=invalid_dropped_count,
        duplicate_timestamp_count=duplicate_timestamp_count,
        observation_count=observation_count,
        start_recorded_at=grouped['recorded_at'].iloc[0].isoformat(),
        end_recorded_at=grouped['recorded_at'].iloc[-1].isoformat(),
        sufficiency=build_sufficiency_summary(observation_count),
    )
