from datetime import date, timedelta
from typing import Any

import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied
from django.utils import timezone

from .comparisons import compare_date_ranges
from .records import get_user_records_dataframe, resolve_records_dataframe


def _format_comparison_window(
    window_key: str,
    window_label: str,
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Enrich compare_date_ranges output with readable change summaries and missing-data/zero-baseline warnings."""
    period_a = comparison['period_a']
    period_b = comparison['period_b']
    metric_summaries: list[dict[str, Any]] = []

    for metric in comparison['metrics']:
        count_prev = int(metric['period_a_count'])
        count_curr = int(metric['period_b_count'])
        unit = metric['unit']
        label = metric['label']

        for comp_key, comp_data in metric['components'].items():
            mean_prev = comp_data['period_a'].get('mean')
            mean_curr = comp_data['period_b'].get('mean')
            abs_change = comp_data['absolute_change'].get('mean')
            pct_change = comp_data['percentage_change'].get('mean')
            zero_baseline = mean_prev is not None and mean_prev == 0.0
            warnings: list[str] = []

            if count_curr == 0 and count_prev == 0:
                status = 'no_data'
                narrative = (
                    f'No {label} ({unit}) measurements were recorded in either '
                    f'{window_label.lower()} window.'
                )
                warnings.append('Both periods have zero measurements.')
            elif count_prev == 0:
                status = 'missing_previous'
                narrative = (
                    f'{count_curr} {label} ({unit}) measurement(s) logged in the current '
                    f'window (mean {mean_curr:.2f} {unit}), with no prior-period records to compare against.'
                )
                warnings.append('Prior period has no recorded measurements; change cannot be calculated.')
            elif count_curr == 0:
                status = 'missing_current'
                narrative = (
                    f'No {label} ({unit}) measurements logged in the current window '
                    f'(prior period mean was {mean_prev:.2f} {unit} across {count_prev} record(s)).'
                )
                warnings.append('Current period has no recorded measurements.')
            else:
                status = 'comparable'
                if abs_change is None:
                    narrative = (
                        f'{label} ({unit}) average is {mean_curr:.2f} {unit} vs '
                        f'{mean_prev:.2f} {unit} in the prior period.'
                    )
                elif abs(abs_change) < 1e-6:
                    narrative = (
                        f'{label} ({unit}) average was unchanged at {mean_curr:.2f} {unit} '
                        f'compared with {mean_prev:.2f} {unit} in the prior period.'
                    )
                else:
                    direction = 'higher' if abs_change > 0 else 'lower'
                    pct_text = (
                        f' ({pct_change:+.2f}%)'
                        if pct_change is not None
                        else ' (percentage change unavailable due to zero baseline)'
                    )
                    narrative = (
                        f'{label} ({unit}) average was {abs(abs_change):.2f} {unit} {direction}{pct_text} '
                        f'({mean_curr:.2f} vs {mean_prev:.2f} {unit}; '
                        f'{count_curr} current vs {count_prev} prior record(s)).'
                    )
                if zero_baseline:
                    warnings.append('Percentage change omitted because the prior-period baseline is zero.')
                if count_curr < 3 or count_prev < 3:
                    warnings.append('Small sample size in one or both periods limits reliability.')

            display_label = (
                f'{label} — {comp_data["label"]}'
                if len(metric['components']) > 1
                else label
            )
            metric_summaries.append(
                {
                    'record_type': metric['record_type'],
                    'component': comp_key,
                    'label': display_label,
                    'unit': unit,
                    'status': status,
                    'previous_count': count_prev,
                    'current_count': count_curr,
                    'previous_mean': round(mean_prev, 2) if mean_prev is not None else None,
                    'current_mean': round(mean_curr, 2) if mean_curr is not None else None,
                    'absolute_change': round(abs_change, 2) if abs_change is not None else None,
                    'percentage_change': round(pct_change, 2) if pct_change is not None else None,
                    'zero_baseline': zero_baseline,
                    'narrative': narrative,
                    'warnings': warnings,
                }
            )

    return {
        'window_key': window_key,
        'window_label': window_label,
        'previous_period': period_a,
        'current_period': period_b,
        'metrics': metric_summaries,
        'comparable_count': sum(1 for item in metric_summaries if item['status'] == 'comparable'),
        'disclaimer': comparison['disclaimer'],
    }


def _calendar_month_bounds(anchor: date) -> tuple[tuple[date, date], tuple[date, date]]:
    curr_start = anchor.replace(day=1)
    prev_end = curr_start - timedelta(days=1)
    prev_start = prev_end.replace(day=1)
    return (prev_start, prev_end), (curr_start, anchor)


def build_personalized_period_comparisons(
    user: AbstractBaseUser,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build weekly, monthly, and selected-range comparisons reusing compare_date_ranges()."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required for period comparisons.')

    anchor_end = end_date or timezone.localdate()

    # Current week (last 7 days inclusive) vs previous 7 days.
    week_curr_start = anchor_end - timedelta(days=6)
    week_prev_end = week_curr_start - timedelta(days=1)
    week_prev_start = week_prev_end - timedelta(days=6)

    # Current month-to-date vs previous calendar month.
    (month_prev_start, month_prev_end), (month_curr_start, month_curr_end) = (
        _calendar_month_bounds(anchor_end)
    )

    earliest = min(week_prev_start, month_prev_start)
    if start_date is not None:
        duration = max(1, (anchor_end - start_date).days + 1)
        range_prev_end = start_date - timedelta(days=1)
        range_prev_start = range_prev_end - timedelta(days=duration - 1)
        earliest = min(earliest, range_prev_start)
    else:
        range_prev_start = None
        range_prev_end = None

    resolved = resolve_records_dataframe(
        user,
        start_date=earliest,
        end_date=anchor_end,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )

    weekly_raw = compare_date_ranges(
        user,
        week_prev_start,
        week_prev_end,
        week_curr_start,
        anchor_end,
        dataframe=resolved,
    )
    monthly_raw = compare_date_ranges(
        user,
        month_prev_start,
        month_prev_end,
        month_curr_start,
        month_curr_end,
        dataframe=resolved,
    )

    windows = {
        'weekly': _format_comparison_window('weekly', 'Last 7 days vs. prior 7 days', weekly_raw),
        'monthly': _format_comparison_window('monthly', 'This month vs. previous month', monthly_raw),
    }

    if start_date is not None and range_prev_start is not None and range_prev_end is not None:
        selected_raw = compare_date_ranges(
            user,
            range_prev_start,
            range_prev_end,
            start_date,
            anchor_end,
            dataframe=resolved,
        )
        windows['selected_range'] = _format_comparison_window(
            'selected_range',
            'Selected range vs. prior equal period',
            selected_raw,
        )

    return {
        'anchor_date': anchor_end.isoformat(),
        'windows': windows,
        'weekly': windows['weekly'],
        'monthly': windows['monthly'],
        'selected_range': windows.get('selected_range'),
        'disclaimer': weekly_raw['disclaimer'],
    }
