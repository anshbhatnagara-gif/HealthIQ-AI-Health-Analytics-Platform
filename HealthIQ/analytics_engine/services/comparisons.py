import math
from datetime import date, datetime
from typing import Any

import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError

from health_records.models import HealthRecord

from .descriptive import build_descriptive_summary
from .insights import _METRICS, _localize_records, _records_for_range
from .metrics import filter_valid_metric_records
from .records import get_user_records_dataframe, resolve_records_dataframe

_COMPARISON_DISCLAIMER = (
    'Period comparisons are mathematical summaries of recorded measurements '
    'across two date ranges. They are not medical advice or a diagnosis.'
)

_COMPARISON_STAT_SPECS: tuple[tuple[str, str], ...] = (
    ('Mean', 'mean'),
    ('Median', 'median'),
    ('Minimum', 'min'),
    ('Maximum', 'max'),
    ('Standard deviation', 'std'),
    ('Variance', 'variance'),
    ('Range', 'range'),
    ('IQR', 'iqr'),
    ('25th percentile', 'p25'),
    ('75th percentile', 'p75'),
    ('90th percentile', 'p90'),
)


def _finite_number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _round_finite(value: float | None, digits: int = 4) -> float | None:
    finite = _finite_number(value)
    if finite is None:
        return None
    rounded = round(finite, digits)
    return 0.0 if rounded == 0.0 else rounded


def _validate_comparison_ranges(
    period_a_start: date,
    period_a_end: date,
    period_b_start: date,
    period_b_end: date,
) -> None:
    for bound in (period_a_start, period_a_end, period_b_start, period_b_end):
        if not isinstance(bound, date) or isinstance(bound, datetime):
            raise ValidationError(
                'Comparison date filters must be calendar dates.'
            )

    if period_a_start > period_a_end:
        raise ValidationError(
            'Period A start date must be on or before Period A end date.'
        )
    if period_b_start > period_b_end:
        raise ValidationError(
            'Period B start date must be on or before Period B end date.'
        )
    if (period_a_start, period_a_end) == (period_b_start, period_b_end):
        raise ValidationError(
            'Period A and Period B must cover different date ranges.'
        )


def _empty_component_stats() -> dict[str, float | None]:
    return {stat_key: None for _, stat_key in _COMPARISON_STAT_SPECS}


def _extract_component_stats(
    dataframe: pd.DataFrame,
    record_type: str,
) -> tuple[int, dict[str, dict[str, float | None]]]:
    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        empty_components = {
            'systolic': _empty_component_stats(),
            'diastolic': _empty_component_stats(),
        }
    else:
        empty_components = {'value': _empty_component_stats()}

    summaries = build_descriptive_summary(dataframe)
    if not summaries:
        return 0, empty_components

    summary = summaries[0]
    count = int(summary['count'])
    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        components = {
            'systolic': {
                stat_key: _finite_number(summary.get(f'{stat_key}_systolic'))
                for _, stat_key in _COMPARISON_STAT_SPECS
            },
            'diastolic': {
                stat_key: _finite_number(summary.get(f'{stat_key}_diastolic'))
                for _, stat_key in _COMPARISON_STAT_SPECS
            },
        }
    else:
        components = {
            'value': {
                stat_key: _finite_number(summary.get(stat_key))
                for _, stat_key in _COMPARISON_STAT_SPECS
            },
        }
    return count, components


def _build_component_comparison(
    label: str,
    stats_a: dict[str, float | None],
    stats_b: dict[str, float | None],
) -> dict[str, Any]:
    absolute_change: dict[str, float | None] = {}
    percentage_change: dict[str, float | None] = {}
    rows: list[dict[str, Any]] = []

    for stat_label, stat_key in _COMPARISON_STAT_SPECS:
        val_a = stats_a.get(stat_key)
        val_b = stats_b.get(stat_key)
        abs_delta = None
        pct_delta = None
        if val_a is not None and val_b is not None:
            abs_delta = _round_finite(val_b - val_a, digits=4)
            if val_a != 0.0:
                pct_delta = _round_finite(
                    ((val_b - val_a) / abs(val_a)) * 100.0,
                    digits=4,
                )
        absolute_change[stat_key] = abs_delta
        percentage_change[stat_key] = pct_delta
        rows.append(
            {
                'key': stat_key,
                'label': stat_label,
                'period_a': val_a,
                'period_b': val_b,
                'absolute_change': abs_delta,
                'percentage_change': pct_delta,
            }
        )

    return {
        'label': label,
        'period_a': dict(stats_a),
        'period_b': dict(stats_b),
        'absolute_change': absolute_change,
        'percentage_change': percentage_change,
        'rows': rows,
    }


def compare_date_ranges(
    user: AbstractBaseUser,
    period_a_start: date,
    period_a_end: date,
    period_b_start: date,
    period_b_end: date,
    *,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare descriptive statistics between baseline Period A and target Period B."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to access health records.')

    _validate_comparison_ranges(
        period_a_start,
        period_a_end,
        period_b_start,
        period_b_end,
    )

    fetch_start = min(period_a_start, period_b_start)
    fetch_end = max(period_a_end, period_b_end)
    resolved = resolve_records_dataframe(
        user,
        start_date=fetch_start,
        end_date=fetch_end,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )

    localized = _localize_records(resolved)
    period_a_records = _records_for_range(localized, period_a_start, period_a_end)
    period_b_records = _records_for_range(localized, period_b_start, period_b_end)

    overlap_start = max(period_a_start, period_b_start)
    overlap_end = min(period_a_end, period_b_end)
    overlap_days = (
        (overlap_end - overlap_start).days + 1
        if overlap_start <= overlap_end
        else 0
    )

    metrics: list[dict[str, Any]] = []
    for record_type, label, units in _METRICS:
        for unit in units:
            group_a = filter_valid_metric_records(period_a_records, record_type, unit)
            group_b = filter_valid_metric_records(period_b_records, record_type, unit)
            count_a, comp_stats_a = _extract_component_stats(group_a, record_type)
            count_b, comp_stats_b = _extract_component_stats(group_b, record_type)

            if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
                component_specs = (
                    ('systolic', 'Systolic'),
                    ('diastolic', 'Diastolic'),
                )
            else:
                component_specs = (('value', label),)

            components = {
                comp_key: _build_component_comparison(
                    comp_label,
                    comp_stats_a[comp_key],
                    comp_stats_b[comp_key],
                )
                for comp_key, comp_label in component_specs
            }

            metrics.append(
                {
                    'record_type': record_type,
                    'label': label,
                    'unit': unit,
                    'period_a_count': count_a,
                    'period_b_count': count_b,
                    'measurement_count_change': count_b - count_a,
                    'components': components,
                }
            )

    return {
        'baseline': 'period_a',
        'target': 'period_b',
        'period_a': {
            'start_date': period_a_start.isoformat(),
            'end_date': period_a_end.isoformat(),
            'duration_days': (period_a_end - period_a_start).days + 1,
            'label': f'{period_a_start.isoformat()} to {period_a_end.isoformat()}',
        },
        'period_b': {
            'start_date': period_b_start.isoformat(),
            'end_date': period_b_end.isoformat(),
            'duration_days': (period_b_end - period_b_start).days + 1,
            'label': f'{period_b_start.isoformat()} to {period_b_end.isoformat()}',
        },
        'overlap_detected': overlap_days > 0,
        'overlap_days': overlap_days,
        'disclaimer': _COMPARISON_DISCLAIMER,
        'metrics': metrics,
    }
