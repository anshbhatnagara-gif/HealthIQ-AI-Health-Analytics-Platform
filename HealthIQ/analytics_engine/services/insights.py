import math
from datetime import date, datetime, timedelta
from typing import Literal

import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import ValidationError
from django.utils import timezone

from health_records.models import HealthRecord

from .descriptive import build_descriptive_summary
from .metrics import filter_valid_metric_records
from .records import (
    get_user_records_dataframe,
    prepare_time_series_dataframe,
    resolve_records_dataframe,
)

InsightPeriod = Literal['week', 'month', 'year']
MAX_INSIGHT_BUCKETS = 525

_METRICS = (
    (
        HealthRecord.RecordType.BLOOD_PRESSURE,
        'Blood Pressure',
        (HealthRecord.Unit.MMHG,),
    ),
    (
        HealthRecord.RecordType.HEART_RATE,
        'Heart Rate',
        (HealthRecord.Unit.BPM,),
    ),
    (
        HealthRecord.RecordType.BLOOD_GLUCOSE,
        'Blood Glucose',
        (HealthRecord.Unit.MG_DL,),
    ),
    (
        HealthRecord.RecordType.BODY_TEMPERATURE,
        'Body Temperature',
        (HealthRecord.Unit.CELSIUS, HealthRecord.Unit.FAHRENHEIT),
    ),
)

_STATISTIC_LABELS = {
    HealthRecord.RecordType.BLOOD_PRESSURE: (
        ('Average systolic', 'average_systolic'),
        ('Minimum systolic', 'minimum_systolic'),
        ('Maximum systolic', 'maximum_systolic'),
        ('Average diastolic', 'average_diastolic'),
        ('Minimum diastolic', 'minimum_diastolic'),
        ('Maximum diastolic', 'maximum_diastolic'),
    ),
}


def _validate_period_range(
    start_date: date,
    end_date: date,
    period: str,
) -> InsightPeriod:
    if (
        not isinstance(start_date, date)
        or isinstance(start_date, datetime)
        or not isinstance(end_date, date)
        or isinstance(end_date, datetime)
    ):
        raise ValidationError('Insight date filters must be calendar dates.')
    if start_date > end_date:
        raise ValidationError('The start of the date range must not follow its end.')
    if period in ('week', 'month', 'year'):
        return period
    raise ValidationError({'period': 'Select week, month, or year.'})


def _period_start(day: date, period: InsightPeriod) -> date:
    if period == 'week':
        return day - timedelta(days=day.weekday())
    if period == 'year':
        return date(day.year, 1, 1)
    return day.replace(day=1)


def _next_period(day: date, period: InsightPeriod) -> date:
    try:
        if period == 'week':
            return day + timedelta(days=7)
        if period == 'year':
            return date(day.year + 1, 1, 1)
        if day.month == 12:
            return day.replace(year=day.year + 1, month=1)
        return day.replace(month=day.month + 1)
    except (OverflowError, ValueError) as error:
        raise ValidationError('The selected period exceeds the supported date range.') from error


def _period_label(day: date, period: InsightPeriod) -> str:
    if period == 'week':
        return f'Week of {day.isoformat()}'
    if period == 'year':
        return str(day.year)
    return day.strftime('%B %Y')


def _estimate_bucket_count(
    first_period: date,
    last_period: date,
    period: InsightPeriod,
) -> int:
    if first_period > last_period:
        return 0
    if period == 'week':
        return ((last_period - first_period).days // 7) + 1
    if period == 'month':
        return (
            (last_period.year - first_period.year) * 12
            + (last_period.month - first_period.month)
            + 1
        )
    return (last_period.year - first_period.year) + 1


def _validate_bucket_limit(
    start_date: date,
    end_date: date,
    period: InsightPeriod,
) -> tuple[date, date, int]:
    first_period = _period_start(start_date, period)
    last_period = _period_start(end_date, period)
    bucket_count = _estimate_bucket_count(first_period, last_period, period)
    if bucket_count > MAX_INSIGHT_BUCKETS:
        raise ValidationError(
            f'The selected date range spans {bucket_count} {period} periods, '
            f'which exceeds the maximum of {MAX_INSIGHT_BUCKETS}. '
            'Select a shorter date range or a wider interval (month or year).'
        )
    return first_period, last_period, bucket_count


def _generate_periods(
    start_date: date,
    end_date: date,
    period: InsightPeriod,
) -> list[date]:
    first_period, last_period, _ = _validate_bucket_limit(
        start_date,
        end_date,
        period,
    )
    periods: list[date] = []
    current_period = first_period
    while True:
        periods.append(current_period)
        if current_period >= last_period:
            break
        current_period = _next_period(current_period, period)
    return periods


def _empty_statistics(record_type: str) -> dict[str, float | None]:
    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        return {
            'average_systolic': None,
            'minimum_systolic': None,
            'maximum_systolic': None,
            'average_diastolic': None,
            'minimum_diastolic': None,
            'maximum_diastolic': None,
        }
    return {'average': None, 'minimum': None, 'maximum': None}


def _statistic_rows(
    statistics: dict[str, float | None],
    record_type: str,
) -> list[dict[str, str | float]]:
    labels = _STATISTIC_LABELS.get(
        record_type,
        (('Average', 'average'), ('Minimum', 'minimum'), ('Maximum', 'maximum')),
    )
    return [
        {'label': label, 'value': value}
        for label, key in labels
        if (value := statistics[key]) is not None
    ]


def _summarize_records(
    dataframe: pd.DataFrame,
    record_type: str,
) -> dict[str, int | float | None]:
    empty = {
        'measurement_count': 0,
        **_empty_statistics(record_type),
    }
    summaries = build_descriptive_summary(dataframe)
    if not summaries:
        return empty

    summary = summaries[0]
    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        statistics = {
            'average_systolic': float(summary['mean_systolic']),
            'minimum_systolic': float(summary['min_systolic']),
            'maximum_systolic': float(summary['max_systolic']),
            'average_diastolic': float(summary['mean_diastolic']),
            'minimum_diastolic': float(summary['min_diastolic']),
            'maximum_diastolic': float(summary['max_diastolic']),
        }
    else:
        statistics = {
            'average': float(summary['mean']),
            'minimum': float(summary['min']),
            'maximum': float(summary['max']),
        }
    return {
        'measurement_count': int(summary['count']),
        **statistics,
    }


def _localize_records(dataframe: pd.DataFrame) -> pd.DataFrame:
    ordered = prepare_time_series_dataframe(dataframe)
    localized = ordered.copy()
    if localized.empty:
        localized['_local_date'] = pd.Series(dtype=object)
        return localized

    local_times = localized['recorded_at'].dt.tz_convert(
        timezone.get_current_timezone()
    )
    localized['_local_date'] = local_times.dt.date
    return localized


def _records_for_range(
    dataframe: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe.copy()
    return dataframe.loc[
        (dataframe['_local_date'] >= start_date)
        & (dataframe['_local_date'] <= end_date)
    ].copy()


def _metric_groups(
    dataframe: pd.DataFrame,
) -> list[tuple[str, str, str, pd.DataFrame]]:
    groups = []
    for record_type, label, units in _METRICS:
        for unit in units:
            group = filter_valid_metric_records(dataframe, record_type, unit)
            group = _localize_records(group)
            groups.append((record_type, label, unit, group))
    return groups


def _build_period_series(
    dataframe: pd.DataFrame,
    start_date: date,
    end_date: date,
    period: InsightPeriod,
) -> list[dict[str, object]]:
    periods = _generate_periods(start_date, end_date, period)

    series = []
    for record_type, label, unit, group in _metric_groups(dataframe):
        summaries_by_bucket: dict[date, dict[str, int | float | None]] = {}
        if not group.empty:
            scoped = _records_for_range(group, start_date, end_date)
            if not scoped.empty:
                scoped['_bucket_start'] = [
                    _period_start(day, period)
                    for day in scoped['_local_date']
                ]
                for bucket_start, bucket_df in scoped.groupby(
                    '_bucket_start',
                    sort=False,
                ):
                    summaries_by_bucket[bucket_start] = _summarize_records(
                        bucket_df,
                        record_type,
                    )

        empty_stats = _empty_statistics(record_type)
        points = []
        has_measurements = False
        for period_start in periods:
            summary = summaries_by_bucket.get(period_start)
            if summary is None:
                points.append(
                    {
                        'period_start': period_start.isoformat(),
                        'label': _period_label(period_start, period),
                        'measurement_count': 0,
                        'statistics': dict(empty_stats),
                        'statistic_rows': [],
                    }
                )
            else:
                measurement_count = summary['measurement_count']
                if measurement_count:
                    has_measurements = True
                statistics = {
                    key: value
                    for key, value in summary.items()
                    if key != 'measurement_count'
                }
                points.append(
                    {
                        'period_start': period_start.isoformat(),
                        'label': _period_label(period_start, period),
                        'measurement_count': measurement_count,
                        'statistics': statistics,
                        'statistic_rows': _statistic_rows(statistics, record_type),
                    }
                )
        series.append(
            {
                'record_type': record_type,
                'label': label,
                'unit': unit,
                'has_measurements': has_measurements,
                'points': points,
            }
        )
    return series


def _comparison_rows(
    current: dict[str, int | float | None],
    previous: dict[str, int | float | None],
    record_type: str,
) -> list[dict[str, str | float | None]]:
    labels = _STATISTIC_LABELS.get(
        record_type,
        (('Average', 'average'), ('Minimum', 'minimum'), ('Maximum', 'maximum')),
    )
    rows = []
    for label, key in labels:
        current_value = current[key]
        previous_value = previous[key]
        change = None
        percentage_change = None
        if (
            current['measurement_count']
            and previous['measurement_count']
            and current_value is not None
            and previous_value is not None
        ):
            change = round(current_value - previous_value, 2)
            if previous_value != 0:
                pct = ((current_value - previous_value) / abs(previous_value)) * 100.0
                if math.isfinite(pct):
                    percentage_change = round(pct, 2)
        rows.append(
            {
                'label': label,
                'current': current_value,
                'previous': previous_value,
                'change': change,
                'percentage_change': percentage_change,
            }
        )
    return rows


def _build_comparisons(
    current_records: pd.DataFrame,
    previous_records: pd.DataFrame,
) -> list[dict[str, object]]:
    comparisons = []
    current_groups = _metric_groups(current_records)
    previous_groups = _metric_groups(previous_records)
    for current_group, previous_group in zip(current_groups, previous_groups):
        record_type, label, unit, current_data = current_group
        previous_data = previous_group[3]
        current = _summarize_records(current_data, record_type)
        previous = _summarize_records(previous_data, record_type)
        comparisons.append(
            {
                'record_type': record_type,
                'label': label,
                'unit': unit,
                'current': current,
                'previous': previous,
                'measurement_count_change': (
                    current['measurement_count'] - previous['measurement_count']
                ),
                'statistic_rows': _comparison_rows(
                    current,
                    previous,
                    record_type,
                ),
            }
        )
    return comparisons


def _build_consistency(
    dataframe: pd.DataFrame,
) -> list[dict[str, object]]:
    consistency = []
    for record_type, label, unit, group in _metric_groups(dataframe):
        timestamps = group['recorded_at'].sort_values()
        gaps = timestamps.diff().dropna().dt.total_seconds() / 86400
        consistency.append(
            {
                'record_type': record_type,
                'label': label,
                'unit': unit,
                'measurement_count': len(group),
                'active_days': int(group['_local_date'].nunique()),
                'median_gap_days': (
                    round(float(gaps.median()), 2) if not gaps.empty else None
                ),
            }
        )
    return consistency


def _build_trend_summaries(
    dataframe: pd.DataFrame,
) -> list[dict[str, object]]:
    summaries = []
    for record_type, label, unit, group in _metric_groups(dataframe):
        group = prepare_time_series_dataframe(group)
        first: dict[str, float] = {}
        last: dict[str, float] = {}
        changes: dict[str, float] = {}
        if not group.empty:
            first_row = group.iloc[0]
            last_row = group.iloc[-1]
            columns = (
                ('systolic', 'diastolic')
                if record_type == HealthRecord.RecordType.BLOOD_PRESSURE
                else ('measurement_value',)
            )
            for column in columns:
                output_key = (
                    column
                    if column != 'measurement_value'
                    else 'value'
                )
                first[output_key] = float(first_row[column])
                last[output_key] = float(last_row[column])
                changes[output_key] = round(
                    last[output_key] - first[output_key],
                    2,
                )
        summaries.append(
            {
                'record_type': record_type,
                'label': label,
                'unit': unit,
                'measurement_count': len(group),
                'first': first,
                'last': last,
                'absolute_change': changes,
            }
        )
    return summaries


def _previous_range(start_date: date, end_date: date) -> tuple[date, date]:
    duration = (end_date - start_date).days + 1
    try:
        previous_end = start_date - timedelta(days=1)
        previous_start = previous_end - timedelta(days=duration - 1)
    except OverflowError as error:
        raise ValidationError('The selected range has no representable prior period.') from error
    return previous_start, previous_end


def _default_period_start(end_date: date, period: InsightPeriod) -> date:
    try:
        if period == 'week':
            return _period_start(end_date, period) - timedelta(weeks=11)
        if period == 'year':
            if end_date.year <= 4:
                raise ValidationError(
                    'The selected period exceeds the supported date range.'
                )
            return date(end_date.year - 4, 1, 1)
        year = end_date.year
        month = end_date.month - 11
        while month <= 0:
            year -= 1
            month += 12
        return date(year, month, 1)
    except (OverflowError, ValueError) as error:
        raise ValidationError('The selected period exceeds the supported date range.') from error


def get_user_health_insights(
    user: AbstractBaseUser,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    period: str = 'month',
    dataframe: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Return descriptive, unit-aware period and cadence summaries for one user."""
    if period not in ('week', 'month', 'year'):
        raise ValidationError({'period': 'Select week, month, or year.'})
    today = timezone.localdate()
    end_date = end_date or today
    start_date = start_date or _default_period_start(end_date, period)
    period = _validate_period_range(start_date, end_date, period)
    _validate_bucket_limit(start_date, end_date, period)
    previous_start, previous_end = _previous_range(start_date, end_date)

    dataframe = resolve_records_dataframe(
        user,
        start_date=previous_start,
        end_date=end_date,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )
    localized = _localize_records(dataframe)
    current_records = _records_for_range(localized, start_date, end_date)
    previous_records = _records_for_range(localized, previous_start, previous_end)

    return {
        'period': period,
        'start_date': start_date.isoformat(),
        'end_date': end_date.isoformat(),
        'previous_start_date': previous_start.isoformat(),
        'previous_end_date': previous_end.isoformat(),
        'series': _build_period_series(
            current_records,
            start_date,
            end_date,
            period,
        ),
        'comparisons': _build_comparisons(current_records, previous_records),
        'consistency': _build_consistency(current_records),
        'trend_summaries': _build_trend_summaries(current_records),
    }
