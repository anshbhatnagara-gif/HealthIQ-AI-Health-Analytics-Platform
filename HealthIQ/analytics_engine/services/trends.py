from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import ValidationError

from health_records.models import HealthRecord

from .metrics import filter_valid_metric_records
from .records import get_user_records_dataframe, prepare_time_series_dataframe

TrendDirection = Literal[
    'increasing',
    'decreasing',
    'stable',
    'insufficient_data',
]

DEFAULT_MINIMUM_TREND_POINTS = 3
DEFAULT_ROLLING_WINDOW = 3
DEFAULT_STABLE_SLOPE_THRESHOLD = 0.005
DEFAULT_STABLE_RELATIVE_CHANGE_THRESHOLD = 0.01

_METRIC_CONFIG = (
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

_TREND_DISCLAIMER = (
    'Trend directions and variability summaries are mathematical descriptions '
    'of recorded measurements only. They are not medical advice, a diagnosis, '
    'or an assessment of whether a measurement is healthy or unhealthy.'
)


@dataclass(frozen=True, slots=True)
class TrendThresholds:
    """Configurable mathematical thresholds for descriptive trend classification."""

    minimum_points: int = DEFAULT_MINIMUM_TREND_POINTS
    rolling_window: int = DEFAULT_ROLLING_WINDOW
    stable_slope_threshold: float = DEFAULT_STABLE_SLOPE_THRESHOLD
    stable_relative_change_threshold: float = DEFAULT_STABLE_RELATIVE_CHANGE_THRESHOLD

    def __post_init__(self) -> None:
        if self.minimum_points < 2:
            raise ValidationError('minimum_points must be at least 2.')
        if self.rolling_window < 1:
            raise ValidationError('rolling_window must be at least 1.')
        if not np.isfinite(self.stable_slope_threshold) or self.stable_slope_threshold < 0:
            raise ValidationError('stable_slope_threshold must be a non-negative finite number.')
        if (
            not np.isfinite(self.stable_relative_change_threshold)
            or self.stable_relative_change_threshold < 0
        ):
            raise ValidationError(
                'stable_relative_change_threshold must be a non-negative finite number.'
            )


class RollingPoint(TypedDict):
    recorded_at: str
    value: float
    rolling_average: float
    window_size: int


class VariabilitySummary(TypedDict):
    standard_deviation: float | None
    variance: float | None
    min: float | None
    max: float | None
    range: float | None
    iqr: float | None
    coefficient_of_variation: float | None


class ComponentTrend(TypedDict):
    component: str
    measurement_count: int
    direction: TrendDirection
    first_value: float | None
    latest_value: float | None
    first_recorded_at: str | None
    latest_recorded_at: str | None
    absolute_change: float | None
    percentage_change: float | None
    slope_per_day: float | None
    latest_rolling_average: float | None
    rolling_average: list[RollingPoint]
    standard_deviation: float | None
    variability: VariabilitySummary


class MetricTrendGroup(TypedDict):
    record_type: str
    label: str
    unit: str
    measurement_count: int
    components: dict[str, ComponentTrend]


class UserHealthTrends(TypedDict):
    start_date: str | None
    end_date: str | None
    disclaimer: str
    thresholds: dict[str, int | float]
    metrics: list[MetricTrendGroup]


def _round_finite(value: float | None, digits: int = 4) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _empty_variability() -> VariabilitySummary:
    return {
        'standard_deviation': None,
        'variance': None,
        'min': None,
        'max': None,
        'range': None,
        'iqr': None,
        'coefficient_of_variation': None,
    }


def _compute_variability(values: np.ndarray) -> VariabilitySummary:
    if values.size == 0:
        return _empty_variability()

    val_min = float(np.min(values))
    val_max = float(np.max(values))
    val_range = val_max - val_min
    q75, q25 = np.percentile(values, [75, 25])
    iqr = float(q75 - q25)
    mean_val = float(np.mean(values))

    if values.size >= 2:
        std_val = float(np.std(values, ddof=1))
        var_val = float(np.var(values, ddof=1))
        cov = (
            (std_val / abs(mean_val)) * 100.0
            if mean_val != 0.0
            else None
        )
    else:
        std_val = None
        var_val = None
        cov = None

    return {
        'standard_deviation': _round_finite(std_val),
        'variance': _round_finite(var_val),
        'min': _round_finite(val_min),
        'max': _round_finite(val_max),
        'range': _round_finite(val_range),
        'iqr': _round_finite(iqr),
        'coefficient_of_variation': _round_finite(cov),
    }


def _compute_ols_slope_per_day(
    timestamps: pd.Series,
    values: np.ndarray,
) -> tuple[float | None, float]:
    """Return (slope_per_day, duration_days) using ordinary least squares."""
    if values.size < 2:
        return None, 0.0

    first_ts = timestamps.iloc[0]
    elapsed_days = (
        (timestamps - first_ts).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    )
    duration_days = float(elapsed_days[-1] - elapsed_days[0])
    if not np.isfinite(duration_days) or duration_days <= 0.0:
        return 0.0, 0.0

    x_mean = float(np.mean(elapsed_days))
    y_mean = float(np.mean(values))
    x_diff = elapsed_days - x_mean
    denom = float(np.dot(x_diff, x_diff))
    if denom <= 0.0 or not np.isfinite(denom):
        return 0.0, duration_days

    slope = float(np.dot(x_diff, values - y_mean) / denom)
    if not np.isfinite(slope):
        return None, duration_days
    return slope, duration_days


def _classify_direction(
    *,
    count: int,
    slope: float | None,
    duration_days: float,
    values: np.ndarray,
    thresholds: TrendThresholds,
) -> TrendDirection:
    if count < thresholds.minimum_points or slope is None:
        return 'insufficient_data'

    if abs(slope) <= thresholds.stable_slope_threshold:
        return 'stable'

    mean_abs = float(np.mean(np.abs(values)))
    scale = max(mean_abs, 1.0)
    fitted_change = abs(slope * duration_days)
    relative_change = fitted_change / scale
    if relative_change <= thresholds.stable_relative_change_threshold:
        return 'stable'

    return 'increasing' if slope > 0.0 else 'decreasing'


def calculate_component_trend(
    dataframe: pd.DataFrame,
    *,
    value_column: str,
    component_name: str,
    thresholds: TrendThresholds | None = None,
) -> ComponentTrend:
    """Compute descriptive trend statistics for a single unit-pure time series."""
    active_thresholds = thresholds or TrendThresholds()
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError('Expected a Pandas DataFrame.')

    if dataframe.empty or value_column not in dataframe.columns:
        return {
            'component': component_name,
            'measurement_count': 0,
            'direction': 'insufficient_data',
            'first_value': None,
            'latest_value': None,
            'first_recorded_at': None,
            'latest_recorded_at': None,
            'absolute_change': None,
            'percentage_change': None,
            'slope_per_day': None,
            'latest_rolling_average': None,
            'rolling_average': [],
            'standard_deviation': None,
            'variability': _empty_variability(),
        }

    ordered = prepare_time_series_dataframe(dataframe)
    numeric_values = pd.to_numeric(ordered[value_column], errors='coerce')
    finite_mask = np.isfinite(numeric_values.to_numpy(dtype=float))
    clean = ordered.loc[finite_mask].copy()
    clean[value_column] = numeric_values.loc[finite_mask].astype(float)
    clean = clean.reset_index(drop=True)

    count = len(clean)
    if count == 0:
        return {
            'component': component_name,
            'measurement_count': 0,
            'direction': 'insufficient_data',
            'first_value': None,
            'latest_value': None,
            'first_recorded_at': None,
            'latest_recorded_at': None,
            'absolute_change': None,
            'percentage_change': None,
            'slope_per_day': None,
            'latest_rolling_average': None,
            'rolling_average': [],
            'standard_deviation': None,
            'variability': _empty_variability(),
        }

    values_array = clean[value_column].to_numpy(dtype=float)
    first_value = float(values_array[0])
    latest_value = float(values_array[-1])
    first_recorded_at = clean['recorded_at'].iloc[0].isoformat()
    latest_recorded_at = clean['recorded_at'].iloc[-1].isoformat()

    if count >= 2:
        absolute_change = latest_value - first_value
        percentage_change = (
            ((latest_value - first_value) / abs(first_value)) * 100.0
            if first_value != 0.0
            else None
        )
    else:
        absolute_change = None
        percentage_change = None

    slope, duration_days = _compute_ols_slope_per_day(
        clean['recorded_at'],
        values_array,
    )
    direction = _classify_direction(
        count=count,
        slope=slope,
        duration_days=duration_days,
        values=values_array,
        thresholds=active_thresholds,
    )

    window = active_thresholds.rolling_window
    rolling_series = clean[value_column].rolling(window=window, min_periods=1).mean()
    rolling_points: list[RollingPoint] = []
    for idx, (ts, val, roll_val) in enumerate(
        zip(clean['recorded_at'], values_array, rolling_series)
    ):
        if not (np.isfinite(val) and np.isfinite(roll_val)):
            continue
        effective_window = min(idx + 1, window)
        rolling_points.append(
            {
                'recorded_at': ts.isoformat(),
                'value': _round_finite(float(val)),
                'rolling_average': _round_finite(float(roll_val)),
                'window_size': effective_window,
            }
        )

    latest_rolling = (
        rolling_points[-1]['rolling_average'] if rolling_points else None
    )
    variability = _compute_variability(values_array)

    return {
        'component': component_name,
        'measurement_count': count,
        'direction': direction,
        'first_value': _round_finite(first_value),
        'latest_value': _round_finite(latest_value),
        'first_recorded_at': first_recorded_at,
        'latest_recorded_at': latest_recorded_at,
        'absolute_change': _round_finite(absolute_change),
        'percentage_change': _round_finite(percentage_change),
        'slope_per_day': _round_finite(slope),
        'latest_rolling_average': latest_rolling,
        'rolling_average': rolling_points,
        'standard_deviation': variability['standard_deviation'],
        'variability': variability,
    }


def get_user_health_trends(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    record_type: str | None = None,
    thresholds: TrendThresholds | None = None,
) -> UserHealthTrends:
    """Return unit-safe, owner-scoped descriptive trend summaries."""
    active_thresholds = thresholds or TrendThresholds()
    dataframe = get_user_records_dataframe(
        user,
        start_date=start_date,
        end_date=end_date,
        record_type=record_type,
    )

    metrics: list[MetricTrendGroup] = []
    for metric_type, label, units in _METRIC_CONFIG:
        if record_type is not None and metric_type != record_type:
            continue
        for unit in units:
            group = filter_valid_metric_records(dataframe, metric_type, unit)
            if metric_type == HealthRecord.RecordType.BLOOD_PRESSURE:
                systolic_trend = calculate_component_trend(
                    group,
                    value_column='systolic',
                    component_name='systolic',
                    thresholds=active_thresholds,
                )
                diastolic_trend = calculate_component_trend(
                    group,
                    value_column='diastolic',
                    component_name='diastolic',
                    thresholds=active_thresholds,
                )
                components = {
                    'systolic': systolic_trend,
                    'diastolic': diastolic_trend,
                }
                measurement_count = systolic_trend['measurement_count']
            else:
                value_trend = calculate_component_trend(
                    group,
                    value_column='measurement_value',
                    component_name='value',
                    thresholds=active_thresholds,
                )
                components = {'value': value_trend}
                measurement_count = value_trend['measurement_count']

            metrics.append(
                {
                    'record_type': metric_type,
                    'label': label,
                    'unit': unit,
                    'measurement_count': measurement_count,
                    'components': components,
                }
            )

    return {
        'start_date': start_date.isoformat() if start_date is not None else None,
        'end_date': end_date.isoformat() if end_date is not None else None,
        'disclaimer': _TREND_DISCLAIMER,
        'thresholds': {
            'minimum_points': active_thresholds.minimum_points,
            'rolling_window': active_thresholds.rolling_window,
            'stable_slope_threshold': active_thresholds.stable_slope_threshold,
            'stable_relative_change_threshold': (
                active_thresholds.stable_relative_change_threshold
            ),
        },
        'metrics': metrics,
    }
