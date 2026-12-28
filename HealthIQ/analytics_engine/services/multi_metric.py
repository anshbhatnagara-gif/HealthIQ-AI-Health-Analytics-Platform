import math
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError

from health_records.models import HealthRecord

from .descriptive import compute_series_statistics
from .insights import _localize_records
from .metrics import filter_valid_metric_records
from .records import get_user_records_dataframe, resolve_records_dataframe


class MetricSeriesSpec(TypedDict):
    key: str
    record_type: str
    value_column: str
    unit: str
    label: str


METRIC_SERIES_SPECS: dict[str, MetricSeriesSpec] = {
    'blood_pressure:systolic': {
        'key': 'blood_pressure:systolic',
        'record_type': HealthRecord.RecordType.BLOOD_PRESSURE,
        'value_column': 'systolic',
        'unit': HealthRecord.Unit.MMHG,
        'label': 'Blood Pressure — Systolic',
    },
    'blood_pressure:diastolic': {
        'key': 'blood_pressure:diastolic',
        'record_type': HealthRecord.RecordType.BLOOD_PRESSURE,
        'value_column': 'diastolic',
        'unit': HealthRecord.Unit.MMHG,
        'label': 'Blood Pressure — Diastolic',
    },
    'heart_rate:value': {
        'key': 'heart_rate:value',
        'record_type': HealthRecord.RecordType.HEART_RATE,
        'value_column': 'measurement_value',
        'unit': HealthRecord.Unit.BPM,
        'label': 'Heart Rate',
    },
    'blood_glucose:value': {
        'key': 'blood_glucose:value',
        'record_type': HealthRecord.RecordType.BLOOD_GLUCOSE,
        'value_column': 'measurement_value',
        'unit': HealthRecord.Unit.MG_DL,
        'label': 'Blood Glucose',
    },
    'body_temperature:value:c': {
        'key': 'body_temperature:value:c',
        'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
        'value_column': 'measurement_value',
        'unit': HealthRecord.Unit.CELSIUS,
        'label': 'Body Temperature (°C)',
    },
    'body_temperature:value:f': {
        'key': 'body_temperature:value:f',
        'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
        'value_column': 'measurement_value',
        'unit': HealthRecord.Unit.FAHRENHEIT,
        'label': 'Body Temperature (°F)',
    },
}

_SUPPORTED_MODES = ('dual_axis', 'raw', 'normalized')

_MULTI_METRIC_DISCLAIMER = (
    'Multi-metric comparisons are mathematical descriptions of recorded '
    'measurements only. Normalized z-scores compare relative variation around '
    'each series mean and do not imply causation, medical advice, or a diagnosis.'
)


def _round_finite(value: float | None, digits: int = 4) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    rounded = round(numeric, digits)
    return 0.0 if rounded == 0.0 else rounded


def _validate_series_keys(series_keys: Sequence[str]) -> list[str]:
    if not isinstance(series_keys, Sequence) or isinstance(series_keys, (str, bytes)):
        raise ValidationError('Select one or more supported metric series keys.')

    cleaned: list[str] = []
    seen: set[str] = set()
    invalid: list[str] = []
    for raw_key in series_keys:
        if not isinstance(raw_key, str) or raw_key not in METRIC_SERIES_SPECS:
            invalid.append(str(raw_key))
            continue
        if raw_key not in seen:
            seen.add(raw_key)
            cleaned.append(raw_key)

    if invalid:
        supported = ', '.join(METRIC_SERIES_SPECS.keys())
        raise ValidationError(
            f"Unsupported metric series key(s): {', '.join(invalid)}. "
            f'Supported keys: {supported}.'
        )
    if not cleaned:
        raise ValidationError('Select at least one metric series to compare.')
    return cleaned


def _validate_mode(mode: str) -> str:
    if mode not in _SUPPORTED_MODES:
        raise ValidationError(
            {'mode': 'Select dual_axis, raw, or normalized comparison mode.'}
        )
    return 'dual_axis' if mode == 'raw' else mode


def _determine_axis_strategy(
    distinct_units: list[str],
    normalized_mode: str,
) -> str:
    if normalized_mode == 'normalized':
        return 'normalized'
    if len(distinct_units) == 1:
        return 'single_axis'
    if len(distinct_units) == 2:
        return 'dual_axis'
    raise ValidationError(
        'Dual-axis mode supports at most two distinct units. '
        'Select two units or switch to normalized (z-score) mode.'
    )


def compare_multiple_metrics(
    user: AbstractBaseUser,
    series_keys: Sequence[str],
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    mode: str = 'dual_axis',
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare multiple unit-safe health metric series over a selected date range."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to access health records.')

    validated_keys = _validate_series_keys(series_keys)
    validated_mode = _validate_mode(mode)

    distinct_units: list[str] = []
    for key in validated_keys:
        unit = METRIC_SERIES_SPECS[key]['unit']
        if unit not in distinct_units:
            distinct_units.append(unit)

    axis_strategy = _determine_axis_strategy(distinct_units, validated_mode)

    resolved = resolve_records_dataframe(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )
    localized = _localize_records(resolved)

    unit_axis_map: dict[str, str] = {}
    if axis_strategy == 'dual_axis':
        unit_axis_map[distinct_units[0]] = 'y'
        unit_axis_map[distinct_units[1]] = 'y2'
    else:
        for unit in distinct_units:
            unit_axis_map[unit] = 'y'

    series_results: list[dict[str, Any]] = []
    active_date_sets: list[set[date]] = []

    for key in validated_keys:
        spec = METRIC_SERIES_SPECS[key]
        group = filter_valid_metric_records(
            localized,
            spec['record_type'],
            spec['unit'],
        )
        value_col = spec['value_column']

        raw_values_list: list[float] = []
        raw_timestamps: list[str] = []
        raw_local_dates: list[date] = []

        if not group.empty:
            numeric_vals = pd.to_numeric(group[value_col], errors='coerce').to_numpy(
                dtype=float
            )
            for row_idx, val in enumerate(numeric_vals):
                if not math.isfinite(val):
                    continue
                row_ts = group['recorded_at'].iloc[row_idx]
                row_local_date = group['_local_date'].iloc[row_idx]
                raw_values_list.append(float(val))
                raw_timestamps.append(row_ts.isoformat())
                raw_local_dates.append(row_local_date)

        values_array = np.asarray(raw_values_list, dtype=float)
        stats = compute_series_statistics(values_array)
        count = int(stats['count'])
        mean_val = stats['mean']
        std_val = stats['std']

        if count < 2:
            norm_available = False
            norm_reason: str | None = 'insufficient_data'
        elif std_val is None or std_val == 0.0 or not math.isfinite(std_val):
            norm_available = False
            norm_reason = 'zero_variance'
        else:
            norm_available = True
            norm_reason = None

        points: list[dict[str, Any]] = []
        for ts_iso, local_d, raw_val in zip(
            raw_timestamps,
            raw_local_dates,
            raw_values_list,
        ):
            z_score = None
            if norm_available and mean_val is not None and std_val is not None:
                z_score = _round_finite((raw_val - mean_val) / std_val, digits=4)
            points.append(
                {
                    'recorded_at': ts_iso,
                    'local_date': local_d.isoformat(),
                    'raw_value': _round_finite(raw_val, digits=4),
                    'unit': spec['unit'],
                    'z_score': z_score,
                }
            )

        series_dates = set(raw_local_dates)
        active_date_sets.append(series_dates)

        series_results.append(
            {
                'key': key,
                'record_type': spec['record_type'],
                'label': spec['label'],
                'unit': spec['unit'],
                'axis': unit_axis_map[spec['unit']],
                'measurement_count': count,
                'active_days': len(series_dates),
                'statistics': {
                    stat_key: _round_finite(stat_val, digits=4)
                    if stat_key != 'count'
                    else stat_val
                    for stat_key, stat_val in stats.items()
                },
                'normalization_available': norm_available,
                'normalization_unavailable_reason': norm_reason,
                'points': points,
            }
        )

    if len(active_date_sets) >= 2:
        shared_dates = set.intersection(*active_date_sets)
    else:
        shared_dates = set()

    return {
        'mode': validated_mode,
        'axis_strategy': axis_strategy,
        'distinct_units': distinct_units,
        'start_date': start_date.isoformat() if start_date is not None else None,
        'end_date': end_date.isoformat() if end_date is not None else None,
        'daily_co_occurrence_count': len(shared_dates),
        'daily_co_occurrence_dates': sorted(d.isoformat() for d in shared_dates),
        'disclaimer': _MULTI_METRIC_DISCLAIMER,
        'series': series_results,
    }
