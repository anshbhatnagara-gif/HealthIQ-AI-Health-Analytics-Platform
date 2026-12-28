import json
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from typing import Any, TypedDict

import plotly.graph_objects as go
from django.contrib.auth.base_user import AbstractBaseUser

from health_records.models import HealthRecord

from .metrics import (
    MetricAnalytics,
    get_blood_glucose_analytics,
    get_blood_pressure_analytics,
    get_body_temperature_analytics,
    get_heart_rate_analytics,
)
from .trends import DEFAULT_MINIMUM_TREND_POINTS, DEFAULT_ROLLING_WINDOW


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
    xs: list[datetime] = []
    ys: list[float] = []
    values: list[float] = []
    for point in points:
        raw = point.get(value_field)
        val = _finite_value(raw)
        if val is None:
            continue
        values.append(val)
        window_slice = values[-window:]
        avg = sum(window_slice) / len(window_slice)
        if math.isfinite(avg):
            xs.append(point['recorded_at'])
            ys.append(round(avg, 4))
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
) -> ChartPayload:
    """Create a two-trace systolic/diastolic Plotly chart for the supplied user."""
    analytics = get_blood_pressure_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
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
) -> ChartPayload:
    """Create a user-scoped heart-rate trend chart."""
    analytics = get_heart_rate_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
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
) -> ChartPayload:
    """Create a user-scoped blood-glucose trend chart without meal-status inference."""
    analytics = get_blood_glucose_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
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
) -> ChartPayload:
    """Create independent temperature figures for each stored unit."""
    analytics = get_body_temperature_analytics(
        user,
        start_date=start_date,
        end_date=end_date,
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
