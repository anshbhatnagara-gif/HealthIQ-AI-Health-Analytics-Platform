from typing import Any

import plotly.graph_objects as go

from analytics_engine.services.charts import _new_figure, _serialize_figure


def build_ml_prediction_chart(
    prediction_result: dict[str, Any],
    *,
    anomaly_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Plotly chart distinguishing observed history, experimental estimates, and outliers."""
    unit = prediction_result['unit']
    label = prediction_result['metric_label']
    figure = _new_figure(
        f'{label} — Historical vs. Experimental Estimates ({unit})',
        f'{label} ({unit})',
        show_legend=True,
    )

    historical = prediction_result.get('historical_points') or []
    predicted = prediction_result.get('predicted_points') or []

    if historical:
        figure.add_trace(
            go.Scatter(
                name='Observed history (actual)',
                x=[point['recorded_at'] for point in historical],
                y=[point['value'] for point in historical],
                mode='lines+markers',
                line={'color': '#2878A8', 'width': 2},
                marker={'size': 7},
                hovertemplate=(
                    '%{x|%b %d, %Y %H:%M}<br>'
                    f'Observed (actual): %{{y:.2f}} {unit}<extra></extra>'
                ),
            )
        )

    if predicted:
        # Anchor dashed estimate line visually to the last observed point without modifying data.
        line_x = []
        line_y = []
        if historical:
            line_x.append(historical[-1]['recorded_at'])
            line_y.append(historical[-1]['value'])
        line_x.extend(point['recorded_at'] for point in predicted)
        line_y.extend(point['predicted_value'] for point in predicted)

        if prediction_result.get('uncertainty_available'):
            upper_x = [point['recorded_at'] for point in predicted]
            upper_y = [point['upper_bound'] for point in predicted]
            lower_y = [point['lower_bound'] for point in predicted]
            figure.add_trace(
                go.Scatter(
                    name='Upper empirical band',
                    x=upper_x,
                    y=upper_y,
                    mode='lines',
                    line={'width': 0},
                    showlegend=False,
                    hoverinfo='skip',
                )
            )
            figure.add_trace(
                go.Scatter(
                    name='95% empirical residual band (non-clinical)',
                    x=upper_x,
                    y=lower_y,
                    mode='lines',
                    line={'width': 0},
                    fill='tonexty',
                    fillcolor='rgba(217, 119, 6, 0.16)',
                    hovertemplate=(
                        '%{x|%b %d, %Y}<br>'
                        f'Lower empirical band: %{{y:.2f}} {unit}<extra></extra>'
                    ),
                )
            )

        figure.add_trace(
            go.Scatter(
                name='Experimental estimate (predicted)',
                x=line_x,
                y=line_y,
                mode='lines+markers',
                line={'color': '#D97706', 'width': 2, 'dash': 'dash'},
                marker={'size': 7, 'symbol': 'diamond'},
                hovertemplate=(
                    '%{x|%b %d, %Y}<br>'
                    f'Experimental estimate: %{{y:.2f}} {unit}<extra></extra>'
                ),
            )
        )

    outliers = (anomaly_result or {}).get('observations') or []
    if outliers:
        figure.add_trace(
            go.Scatter(
                name='Statistical outlier',
                x=[item['recorded_at'] for item in outliers],
                y=[item['value'] for item in outliers],
                mode='markers',
                marker={
                    'color': '#DC2626',
                    'size': 11,
                    'symbol': 'circle-open',
                    'line': {'width': 2.5, 'color': '#DC2626'},
                },
                hovertemplate=(
                    '%{x|%b %d, %Y %H:%M}<br>'
                    f'Statistical outlier: %{{y:.2f}} {unit}<extra></extra>'
                ),
            )
        )

    return _serialize_figure(figure, unit)


def build_actual_vs_predicted_chart(
    prediction_result: dict[str, Any],
) -> dict[str, Any] | None:
    """Build a chronological holdout Actual vs. Predicted comparison chart."""
    rows = prediction_result.get('actual_vs_predicted') or []
    if not rows:
        return None

    unit = prediction_result['unit']
    label = prediction_result['metric_label']
    figure = _new_figure(
        f'{label} — Holdout Actual vs. Predicted ({unit})',
        f'{label} ({unit})',
        show_legend=True,
    )

    x_vals = [row['recorded_at'] for row in rows]
    figure.add_trace(
        go.Scatter(
            name='Actual holdout observation',
            x=x_vals,
            y=[row['actual_value'] for row in rows],
            mode='lines+markers',
            line={'color': '#0F766E', 'width': 2},
            marker={'size': 7},
            hovertemplate=(
                '%{x|%b %d, %Y %H:%M}<br>'
                f'Actual: %{{y:.2f}} {unit}<extra></extra>'
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            name='Experimental model prediction',
            x=x_vals,
            y=[row['predicted_value'] for row in rows],
            mode='lines+markers',
            line={'color': '#D97706', 'width': 2, 'dash': 'dash'},
            marker={'size': 7, 'symbol': 'diamond'},
            hovertemplate=(
                '%{x|%b %d, %Y %H:%M}<br>'
                f'Predicted: %{{y:.2f}} {unit}<extra></extra>'
            ),
        )
    )

    return _serialize_figure(figure, unit)
