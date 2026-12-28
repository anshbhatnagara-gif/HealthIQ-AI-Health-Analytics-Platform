from datetime import date, datetime
from typing import TypedDict

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser

from health_records.models import HealthRecord

from .descriptive import build_descriptive_summary
from .records import (
    get_user_records_dataframe,
    prepare_time_series_dataframe,
    resolve_records_dataframe,
)


class UnitMetricAnalytics(TypedDict):
    unit: str
    measurement_count: int
    statistics: dict[str, float]
    trend: list[dict[str, str | float]]


class MetricAnalytics(TypedDict):
    record_type: str
    measurement_count: int
    unit_results: list[UnitMetricAnalytics]


_METRIC_UNITS = {
    HealthRecord.RecordType.BLOOD_PRESSURE: (HealthRecord.Unit.MMHG,),
    HealthRecord.RecordType.HEART_RATE: (HealthRecord.Unit.BPM,),
    HealthRecord.RecordType.BLOOD_GLUCOSE: (HealthRecord.Unit.MG_DL,),
    HealthRecord.RecordType.BODY_TEMPERATURE: (
        HealthRecord.Unit.CELSIUS,
        HealthRecord.Unit.FAHRENHEIT,
    ),
}


def filter_valid_metric_records(
    dataframe: pd.DataFrame,
    record_type: str,
    unit: str,
) -> pd.DataFrame:
    """Return a copy containing finite, type-appropriate measurements for one unit."""
    group = dataframe.loc[
        (dataframe['record_type'] == record_type) & (dataframe['unit'] == unit)
    ].copy()
    if group.empty:
        return group

    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        systolic = pd.to_numeric(group['systolic'], errors='coerce').to_numpy(
            dtype=float
        )
        diastolic = pd.to_numeric(group['diastolic'], errors='coerce').to_numpy(
            dtype=float
        )
        valid = (
            np.isfinite(systolic)
            & np.isfinite(diastolic)
            & (diastolic > 0)
            & (systolic > diastolic)
        )
        group = group.loc[valid].copy()
        group['systolic'] = systolic[valid]
        group['diastolic'] = diastolic[valid]
        return group

    values = pd.to_numeric(group['measurement_value'], errors='coerce').to_numpy(
        dtype=float
    )
    valid = np.isfinite(values)
    if record_type in {
        HealthRecord.RecordType.HEART_RATE,
        HealthRecord.RecordType.BLOOD_GLUCOSE,
    }:
        valid &= values > 0
    group = group.loc[valid].copy()
    group['measurement_value'] = values[valid]
    return group


def _statistics_for_record_type(
    summary: dict[str, object],
    record_type: str,
) -> dict[str, float]:
    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        return {
            'average_systolic': float(summary['mean_systolic']),
            'average_diastolic': float(summary['mean_diastolic']),
            'minimum_systolic': float(summary['min_systolic']),
            'maximum_systolic': float(summary['max_systolic']),
            'minimum_diastolic': float(summary['min_diastolic']),
            'maximum_diastolic': float(summary['max_diastolic']),
        }
    return {
        'average': float(summary['mean']),
        'minimum': float(summary['min']),
        'maximum': float(summary['max']),
    }


def _trend_for_records(
    dataframe: pd.DataFrame,
    record_type: str,
    unit: str,
) -> list[dict[str, str | float]]:
    ordered = prepare_time_series_dataframe(dataframe)
    trend: list[dict[str, str | float]] = []
    for row in ordered.itertuples(index=False):
        point: dict[str, str | float] = {
            'recorded_at': row.recorded_at.isoformat(),
            'unit': unit,
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            point['systolic'] = float(row.systolic)
            point['diastolic'] = float(row.diastolic)
        else:
            point['value'] = float(row.measurement_value)
        trend.append(point)
    return trend


def _get_metric_analytics(
    user: AbstractBaseUser,
    record_type: str,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> MetricAnalytics:
    """Build unit-aware descriptive statistics and trends for a user's records."""
    dataframe = resolve_records_dataframe(
        user,
        start_date=start_date,
        end_date=end_date,
        record_type=record_type,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )

    unit_results: list[UnitMetricAnalytics] = []
    for unit in _METRIC_UNITS[record_type]:
        group = filter_valid_metric_records(dataframe, record_type, unit)
        if group.empty:
            continue

        summaries = build_descriptive_summary(group)
        if not summaries:
            continue
        summary = summaries[0]
        unit_results.append(
            {
                'unit': unit,
                'measurement_count': int(summary['count']),
                'statistics': _statistics_for_record_type(summary, record_type),
                'trend': _trend_for_records(group, record_type, unit),
            }
        )

    return {
        'record_type': record_type,
        'measurement_count': sum(
            result['measurement_count'] for result in unit_results
        ),
        'unit_results': unit_results,
    }


def get_blood_pressure_analytics(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> MetricAnalytics:
    """Return separate systolic and diastolic summaries and trends in mmHg."""
    return _get_metric_analytics(
        user,
        HealthRecord.RecordType.BLOOD_PRESSURE,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )


def get_heart_rate_analytics(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> MetricAnalytics:
    """Return descriptive heart-rate statistics and a chronological BPM trend."""
    return _get_metric_analytics(
        user,
        HealthRecord.RecordType.HEART_RATE,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )


def get_blood_glucose_analytics(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> MetricAnalytics:
    """Return descriptive glucose statistics and a chronological mg/dL trend."""
    return _get_metric_analytics(
        user,
        HealthRecord.RecordType.BLOOD_GLUCOSE,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )


def get_body_temperature_analytics(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> MetricAnalytics:
    """Return separate descriptive summaries and trends for °C and °F records."""
    return _get_metric_analytics(
        user,
        HealthRecord.RecordType.BODY_TEMPERATURE,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )
