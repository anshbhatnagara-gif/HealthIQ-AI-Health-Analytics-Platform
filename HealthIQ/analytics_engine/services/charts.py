import json
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from typing import Any, TypedDict

import pandas as pd
import plotly.graph_objects as go
from django.contrib.auth.base_user import AbstractBaseUser

from health_records.models import HealthRecord

from .comparisons import compare_date_ranges
from .multi_metric import compare_multiple_metrics
from .metrics import (
    MetricAnalytics,
    get_blood_glucose_analytics,
    get_blood_pressure_analytics,
    get_body_temperature_analytics,
    get_heart_rate_analytics,
)
from .trends import (
    DEFAULT_MINIMUM_TREND_POINTS,
    DEFAULT_ROLLING_WINDOW,
    TrendThresholds,
    calculate_component_trend,
)


class SerializedFigure(TypedDict):
    unit: str
    figure: dict[str, Any]
    config: dict[str, bool]


class ChartPayload(TypedDict):
    record_type: str
    measurement_count: int
    summaries: list[dict[str, Any]]
    figures: list[SerializedFigure]


def _parse_timestamp(value: object) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            return None
    else:
        return None

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _finite_value(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _clean_trend_points(
    trend: object,
    unit: str,
    value_fields: tuple[str, ...],
) -> list[dict[str, datetime | float]]:
    if not isinstance(trend, Sequence) or isinstance(trend, (str, bytes)):
        return []

    points: list[dict[str, datetime | float]] = []
    for candidate in trend:
        if not isinstance(candidate, Mapping) or candidate.get('unit') != unit:
            continue
        recorded_at = _parse_timestamp(candidate.get('recorded_at'))
        values = {
            field: _finite_value(candidate.get(field))
            for field in value_fields
        }
        if recorded_at is None or any(value is None for value in values.values()):
            continue
        if 'systolic' in values and 'diastolic' in values:
            if values['diastolic'] <= 0 or values['systolic'] <= values['diastolic']:
                continue
        elif value_fields[0] != 'value' or (
            unit in {HealthRecord.Unit.BPM, HealthRecord.Unit.MG_DL}
            and values['value'] <= 0
        ):
            continue

        point: dict[str, datetime | float] = {'recorded_at': recorded_at}
        point.update({
            field: value
            for field, value in values.items()
            if value is not None
        })
        points.append(point)

    return sorted(points, key=lambda point: point['recorded_at'])


def _new_figure(title: str, y_axis_title: str, *, show_legend: bool) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        title={'text': title, 'x': 0.02, 'xanchor': 'left'},
        template='plotly_white',
        hovermode='x unified',
        showlegend=show_legend,
        margin={'l': 65, 'r': 25, 't': 65, 'b': 65},
        xaxis={
            'title': 'Measurement date and time',
            'type': 'date',
            'tickformat': '%b %d<br>%H:%M',
            'showgrid': True,
        },
        yaxis={
            'title': y_axis_title,
            'showgrid': True,
            'zeroline': False,
        },
    )
    return figure


def _serialize_figure(figure: go.Figure, unit: str) -> SerializedFigure:
    return {
        'unit': unit,
        'figure': json.loads(figure.to_json()),
        'config': {
            'responsive': True,
            'displayModeBar': True,
            'displaylogo': False,
        },
    }


def _analytics_payload(
    analytics: MetricAnalytics,
    record_type: str,
    figures: list[SerializedFigure],
    measurement_count: int,
) -> ChartPayload:
    return {
        'record_type': record_type,
        'measurement_count': measurement_count,
        'summaries': [
            {
                'unit': result['unit'],
                'measurement_count': result['measurement_count'],
                'statistics': dict(result['statistics']),
            }
            for result in analytics['unit_results']
        ],
        'figures': figures,
    }


def _metric_groups(
    analytics: MetricAnalytics,
    unit: str,
) -> list[Mapping[str, Any]]:
    return [
        result
        for result in analytics['unit_results']
        if result['unit'] == unit
    ]


def _metric_trend_points(
    analytics: MetricAnalytics,
    unit: str,
    value_fields: tuple[str, ...],
) -> list[dict[str, datetime | float]]:
    points: list[dict[str, datetime | float]] = []
    for group in _metric_groups(analytics, unit):
        points.extend(
            _clean_trend_points(group.get('trend'), unit, value_fields)
        )
    return sorted(points, key=lambda point: point['recorded_at'])


def _rolling_average_series(
    points: list[dict[str, datetime | float]],
    value_field: str,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> tuple[list[datetime], list[float]]:
    if not points:
        return [], []
    series_df = pd.DataFrame(
        [
            {'recorded_at': point['recorded_at'], value_field: point.get(value_field)}
            for point in points
        ]
    )
    trend = calculate_component_trend(
        series_df,
        value_column=value_field,
        component_name=value_field,
        thresholds=TrendThresholds(rolling_window=window),
    )
    xs: list[datetime] = []
    ys: list[float] = []
    for item in trend['rolling_average']:
        parsed_ts = _parse_timestamp(item['recorded_at'])
        rolling_val = _finite_value(item['rolling_average'])
        if parsed_ts is not None and rolling_val is not None:
            xs.append(parsed_ts)
            ys.append(rolling_val)
    return xs, ys


def _build_value_chart(
    analytics: MetricAnalytics,
    record_type: str,
    unit: str,
    title: str,
    y_axis_title: str,
    series_name: str,
) -> ChartPayload:
    points = _metric_trend_points(analytics, unit, ('value',))
    has_overlay = len(points) >= DEFAULT_MINIMUM_TREND_POINTS
    figure = _new_figure(title, y_axis_title, show_legend=has_overlay)
    figure.add_trace(
        go.Scatter(
            name=series_name,
            x=[point['recorded_at'] for point in points],
            y=[point['value'] for point in points],
            mode='lines+markers',
            line={'color': '#2878A8', 'width': 2},
            marker={'size': 7},
            hovertemplate=(
                '%{x|%b %d, %Y %H:%M}<br>'
                f'{series_name}: %{{y:.2f}} {unit}<extra></extra>'
            ),
        )
    )
    if has_overlay:
        roll_x, roll_y = _rolling_average_series(points, 'value')
        if len(roll_x) >= DEFAULT_MINIMUM_TREND_POINTS:
            figure.add_trace(
                go.Scatter(
                    name=f'{series_name} ({DEFAULT_ROLLING_WINDOW}-point avg)',
                    x=roll_x,
                    y=roll_y,
                    mode='lines',
                    line={'color': '#D97706', 'width': 2, 'dash': 'dash'},
                    hovertemplate=(
                        '%{x|%b %d, %Y %H:%M}<br>'
                        f'{DEFAULT_ROLLING_WINDOW}-pt avg: %{{y:.2f}} {unit}<extra></extra>'
                    ),
                )
            )
    return _analytics_payload(
        analytics,
        record_type,
        [_serialize_figure(figure, unit)],
        len(points),
    )


def build_blood_pressure_chart(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> ChartPayload:
    """Create a two-trace systolic/diastolic Plotly chart for the supplied user."""
    analytics = get_blood_pressure_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )
    unit = HealthRecord.Unit.MMHG
    points = _metric_trend_points(analytics, unit, ('systolic', 'diastolic'))
    has_overlay = len(points) >= DEFAULT_MINIMUM_TREND_POINTS
    figure = _new_figure(
        'Blood Pressure Trend',
        'Blood pressure (mmHg)',
        show_legend=True,
    )
    for field, name, color, overlay_color in (
        ('systolic', 'Systolic', '#2878A8', '#D97706'),
        ('diastolic', 'Diastolic', '#38A389', '#7C3AED'),
    ):
        figure.add_trace(
            go.Scatter(
                name=name,
                x=[point['recorded_at'] for point in points],
                y=[point[field] for point in points],
                mode='lines+markers',
                line={'color': color, 'width': 2},
                marker={'size': 7},
                hovertemplate=(
                    '%{x|%b %d, %Y %H:%M}<br>'
                    f'{name}: %{{y:.0f}} mmHg<extra></extra>'
                ),
            )
        )
        if has_overlay:
            roll_x, roll_y = _rolling_average_series(points, field)
            if len(roll_x) >= DEFAULT_MINIMUM_TREND_POINTS:
                figure.add_trace(
                    go.Scatter(
                        name=f'{name} ({DEFAULT_ROLLING_WINDOW}-point avg)',
                        x=roll_x,
                        y=roll_y,
                        mode='lines',
                        line={'color': overlay_color, 'width': 2, 'dash': 'dash'},
                        hovertemplate=(
                            '%{x|%b %d, %Y %H:%M}<br>'
                            f'{name} {DEFAULT_ROLLING_WINDOW}-pt avg: %{{y:.1f}} mmHg<extra></extra>'
                        ),
                    )
                )
    return _analytics_payload(
        analytics,
        HealthRecord.RecordType.BLOOD_PRESSURE,
        [_serialize_figure(figure, unit)],
        len(points),
    )


def build_heart_rate_chart(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> ChartPayload:
    """Create a user-scoped heart-rate trend chart."""
    analytics = get_heart_rate_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )
    return _build_value_chart(
        analytics,
        HealthRecord.RecordType.HEART_RATE,
        HealthRecord.Unit.BPM,
        'Heart Rate Trend',
        'Heart rate (BPM)',
        'Heart rate',
    )


def build_blood_glucose_chart(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> ChartPayload:
    """Create a user-scoped blood-glucose trend chart without meal-status inference."""
    analytics = get_blood_glucose_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )
    return _build_value_chart(
        analytics,
        HealthRecord.RecordType.BLOOD_GLUCOSE,
        HealthRecord.Unit.MG_DL,
        'Blood Glucose Trend',
        'Blood glucose (mg/dL)',
        'Blood glucose',
    )


def build_body_temperature_chart(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    dataframe: pd.DataFrame | None = None,
) -> ChartPayload:
    """Create independent temperature figures for each stored unit."""
    analytics = get_body_temperature_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
    )
    figures: list[SerializedFigure] = []
    measurement_count = 0

    for unit in (HealthRecord.Unit.CELSIUS, HealthRecord.Unit.FAHRENHEIT):
        points = _metric_trend_points(analytics, unit, ('value',))
        if not points:
            continue
        has_overlay = len(points) >= DEFAULT_MINIMUM_TREND_POINTS
        figure = _new_figure(
            f'Body Temperature Trend ({unit})',
            f'Temperature ({unit})',
            show_legend=has_overlay,
        )
        figure.add_trace(
            go.Scatter(
                name=f'Temperature ({unit})',
                x=[point['recorded_at'] for point in points],
                y=[point['value'] for point in points],
                mode='lines+markers',
                line={'color': '#2878A8', 'width': 2},
                marker={'size': 7},
                hovertemplate=(
                    '%{x|%b %d, %Y %H:%M}<br>'
                    f'Temperature: %{{y:.2f}} {unit}<extra></extra>'
                ),
            )
        )
        if has_overlay:
            roll_x, roll_y = _rolling_average_series(points, 'value')
            if len(roll_x) >= DEFAULT_MINIMUM_TREND_POINTS:
                figure.add_trace(
                    go.Scatter(
                        name=f'Temperature ({unit}) ({DEFAULT_ROLLING_WINDOW}-point avg)',
                        x=roll_x,
                        y=roll_y,
                        mode='lines',
                        line={'color': '#D97706', 'width': 2, 'dash': 'dash'},
                        hovertemplate=(
                            '%{x|%b %d, %Y %H:%M}<br>'
                            f'{DEFAULT_ROLLING_WINDOW}-pt avg: %{{y:.2f}} {unit}<extra></extra>'
                        ),
                    )
                )
        figures.append(_serialize_figure(figure, unit))
        measurement_count += len(points)

    return _analytics_payload(
        analytics,
        HealthRecord.RecordType.BODY_TEMPERATURE,
        figures,
        measurement_count,
    )


def _build_period_comparison_chart_from_data(
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Serialize grouped summary bar charts from a precomputed period comparison."""
    period_a_label = f"Period A ({comparison['period_a']['label']})"
    period_b_label = f"Period B ({comparison['period_b']['label']})"
    stat_specs = (
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('Minimum', 'min'),
        ('Maximum', 'max'),
    )

    figures: list[dict[str, Any]] = []
    for metric in comparison['metrics']:
        if metric['period_a_count'] == 0 and metric['period_b_count'] == 0:
            continue

        unit = metric['unit']
        label = metric['label']
        record_type = metric['record_type']
        categories: list[str] = []
        values_a: list[float | None] = []
        values_b: list[float | None] = []

        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            for comp_key, comp_prefix in (
                ('systolic', 'Systolic'),
                ('diastolic', 'Diastolic'),
            ):
                comp = metric['components'][comp_key]
                for stat_label, stat_key in stat_specs:
                    categories.append(f'{comp_prefix} {stat_label}')
                    values_a.append(_finite_value(comp['period_a'].get(stat_key)))
                    values_b.append(_finite_value(comp['period_b'].get(stat_key)))
        else:
            comp = metric['components']['value']
            for stat_label, stat_key in stat_specs:
                categories.append(stat_label)
                values_a.append(_finite_value(comp['period_a'].get(stat_key)))
                values_b.append(_finite_value(comp['period_b'].get(stat_key)))

        figure = _new_figure(
            f'{label} Period Comparison ({unit})',
            f'{label} ({unit})',
            show_legend=True,
        )
        figure.update_layout(barmode='group')
        figure.update_xaxes(
            title_text='Summary statistic',
            type='category',
            tickformat=None,
        )
        for trace_name, trace_values, color in (
            (period_a_label, values_a, '#2878A8'),
            (period_b_label, values_b, '#38A389'),
        ):
            figure.add_trace(
                go.Bar(
                    name=trace_name,
                    x=categories,
                    y=trace_values,
                    marker={'color': color},
                    hovertemplate=(
                        f'{trace_name}<br>%{{x}}: %{{y:.2f}} {unit}<extra></extra>'
                    ),
                )
            )

        serialized = _serialize_figure(figure, unit)
        figures.append(
            {
                'record_type': record_type,
                'label': label,
                **serialized,
            }
        )

    return {
        'period_a': comparison['period_a'],
        'period_b': comparison['period_b'],
        'overlap_detected': comparison['overlap_detected'],
        'overlap_days': comparison['overlap_days'],
        'disclaimer': comparison['disclaimer'],
        'figures': figures,
    }


def build_period_comparison_chart(
    user: AbstractBaseUser,
    period_a_start: date,
    period_a_end: date,
    period_b_start: date,
    period_b_end: date,
    *,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Create unit-separate grouped summary bar charts comparing Period A and Period B."""
    comparison = compare_date_ranges(
        user,
        period_a_start,
        period_a_end,
        period_b_start,
        period_b_end,
        dataframe=dataframe,
    )
    return _build_period_comparison_chart_from_data(comparison)


_MULTI_METRIC_COLORS = (
    '#2878A8',
    '#38A389',
    '#D97706',
    '#7C3AED',
    '#DC2626',
    '#0891B2',
)


def _build_multi_metric_comparison_chart_from_data(
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Serialize a multi-metric Plotly chart from precomputed comparison data."""
    axis_strategy = comparison['axis_strategy']
    distinct_units = comparison['distinct_units']

    if axis_strategy == 'normalized':
        title = 'Multi-Metric Comparison (Normalized z-score)'
        y_title = 'Standardized relative score (z-score, SD from series mean)'
    elif axis_strategy == 'dual_axis':
        title = (
            f'Multi-Metric Comparison '
            f'({distinct_units[0]} vs. {distinct_units[1]})'
        )
        y_title = f'Value ({distinct_units[0]})'
    else:
        title = f'Multi-Metric Comparison ({distinct_units[0]})'
        y_title = f'Value ({distinct_units[0]})'

    figure = _new_figure(title, y_title, show_legend=True)
    if axis_strategy == 'dual_axis':
        figure.update_layout(
            yaxis2={
                'title': f'Value ({distinct_units[1]})',
                'overlaying': 'y',
                'side': 'right',
                'showgrid': False,
                'zeroline': False,
            },
            margin={'l': 65, 'r': 65, 't': 65, 'b': 65},
        )

    skipped_series: list[dict[str, str | None]] = []
    for index, series in enumerate(comparison['series']):
        color = _MULTI_METRIC_COLORS[index % len(_MULTI_METRIC_COLORS)]
        label = series['label']
        unit = series['unit']
        points = series['points']

        if axis_strategy == 'normalized':
            if not series['normalization_available']:
                skipped_series.append(
                    {
                        'key': series['key'],
                        'label': label,
                        'unit': unit,
                        'reason': series['normalization_unavailable_reason'],
                    }
                )
                continue
            valid_points = [
                point for point in points if point['z_score'] is not None
            ]
            figure.add_trace(
                go.Scatter(
                    name=f'{label} ({unit})',
                    x=[point['recorded_at'] for point in valid_points],
                    y=[point['z_score'] for point in valid_points],
                    customdata=[
                        [point['raw_value'], point['unit']]
                        for point in valid_points
                    ],
                    mode='lines+markers',
                    line={'color': color, 'width': 2},
                    marker={'size': 7},
                    hovertemplate=(
                        '%{x|%b %d, %Y %H:%M}<br>'
                        f'{label}: %{{y:.2f}} z-score '
                        '(raw: %{customdata[0]:.2f} %{customdata[1]})'
                        '<extra></extra>'
                    ),
                )
            )
        else:
            axis_ref = 'y2' if series['axis'] == 'y2' else 'y'
            figure.add_trace(
                go.Scatter(
                    name=f'{label} ({unit})',
                    x=[point['recorded_at'] for point in points],
                    y=[point['raw_value'] for point in points],
                    customdata=[
                        [point['raw_value'], point['unit']]
                        for point in points
                    ],
                    yaxis=axis_ref,
                    mode='lines+markers',
                    line={'color': color, 'width': 2},
                    marker={'size': 7},
                    hovertemplate=(
                        '%{x|%b %d, %Y %H:%M}<br>'
                        f'{label}: %{{customdata[0]:.2f}} %{{customdata[1]}}'
                        '<extra></extra>'
                    ),
                )
            )

    serialized = _serialize_figure(
        figure,
        'z-score' if axis_strategy == 'normalized' else ' / '.join(distinct_units),
    )
    return {
        'mode': comparison['mode'],
        'axis_strategy': axis_strategy,
        'distinct_units': distinct_units,
        'start_date': comparison['start_date'],
        'end_date': comparison['end_date'],
        'daily_co_occurrence_count': comparison['daily_co_occurrence_count'],
        'daily_co_occurrence_dates': comparison['daily_co_occurrence_dates'],
        'disclaimer': comparison['disclaimer'],
        'skipped_series': skipped_series,
        'series': [
            {
                'key': series['key'],
                'label': series['label'],
                'unit': series['unit'],
                'axis': series['axis'],
                'measurement_count': series['measurement_count'],
                'active_days': series['active_days'],
                'normalization_available': series['normalization_available'],
                'normalization_unavailable_reason': series[
                    'normalization_unavailable_reason'
                ],
                'statistics': series['statistics'],
            }
            for series in comparison['series']
        ],
        'figure': serialized['figure'],
        'config': serialized['config'],
    }


def build_multi_metric_comparison_chart(
    user: AbstractBaseUser,
    series_keys: Sequence[str],
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    mode: str = 'dual_axis',
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Create a unit-safe single-axis, dual-axis, or z-score multi-metric Plotly chart."""
    comparison = compare_multiple_metrics(
        user,
        series_keys,
        start_date=start_date,
        end_date=end_date,
        mode=mode,
        dataframe=dataframe,
    )
    return _build_multi_metric_comparison_chart_from_data(comparison)
