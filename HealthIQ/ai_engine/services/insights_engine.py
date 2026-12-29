from datetime import date, datetime, timezone as dt_timezone
import hashlib
import math
from typing import Any

import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied
from django.utils import timezone

from analytics_engine.services.correlations import (
    CORRELATION_DISCLAIMER,
    analyze_metric_correlations,
)
from analytics_engine.services.insights import get_user_health_insights
from analytics_engine.services.period_summary import build_personalized_period_comparisons
from analytics_engine.services.records import get_user_records_dataframe, resolve_records_dataframe
from analytics_engine.services.trends import get_user_health_trends
from ml_engine.services.overview import get_user_ml_overview

INSIGHT_DISCLAIMER = (
    'Informational statistical insight only: generated locally from your own '
    'HealthIQ records. It is not medical advice, a diagnosis, or a treatment '
    'recommendation, and does not indicate medical risk or emergencies.'
)

CLASSIFICATION_LABELS = {
    'ordinary_observation': 'Ordinary observation',
    'statistical_outlier': 'Statistical outlier',
    'insufficient_data': 'Insufficient data',
    'uncertain_pattern': 'Uncertain pattern',
    'significant_change': 'Significant historical change',
}

CATEGORY_LABELS = {
    'trend': 'Historical trend',
    'period_comparison': 'Period comparison',
    'anomaly': 'Statistical outlier',
    'correlation': 'Metric correlation',
    'prediction': 'Experimental ML forecast',
    'consistency': 'Recording consistency',
    'data_sufficiency': 'Data sufficiency',
}

# Transparent statistical prioritization weights (never medical-risk scores).
_DEVIATION_WEIGHTS = {
    'none': 0.0,
    'low': 15.0,
    'moderate': 30.0,
    'high': 45.0,
}

_CLASSIFICATION_BONUS = {
    'statistical_outlier': 20.0,
    'significant_change': 15.0,
    'uncertain_pattern': 8.0,
    'ordinary_observation': 4.0,
    'insufficient_data': 0.0,
}

MAX_PERSISTED_INSIGHTS_PER_SYNC = 40
MAX_INSIGHT_HISTORY_RESULTS = 100


def _round_finite(value: float | None, digits: int = 2) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    rounded = round(numeric, digits)
    return 0.0 if rounded == 0.0 else rounded


def _make_fingerprint(
    *,
    category: str,
    metric_key: str,
    period_label: str,
    signature: str,
) -> str:
    raw = f'{category}|{metric_key}|{period_label}|{signature}'.encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _metric_key_for_component(record_type: str, component: str, unit: str) -> str:
    if record_type == 'blood_pressure':
        return f'blood_pressure:{component}'
    if record_type == 'body_temperature':
        suffix = 'c' if 'C' in unit else 'f'
        return f'body_temperature:value:{suffix}'
    return f'{record_type}:value'


def _compute_recency_points(latest_iso: str | None) -> float:
    if not latest_iso:
        return 0.0
    try:
        parsed = datetime.fromisoformat(latest_iso)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt_timezone.utc)
        age_days = max(0.0, (datetime.now(dt_timezone.utc) - parsed).total_seconds() / 86400.0)
    except ValueError:
        return 0.0
    if age_days <= 3:
        return 15.0
    if age_days <= 7:
        return 11.0
    if age_days <= 14:
        return 7.0
    if age_days <= 30:
        return 4.0
    return 1.0


def _compute_sufficiency_points(sample_count: int) -> float:
    if sample_count >= 20:
        return 12.0
    if sample_count >= 12:
        return 9.0
    if sample_count >= 6:
        return 5.0
    if sample_count >= 3:
        return 2.0
    return 0.0


def _compute_consistency_points(
    *,
    is_consistent: bool,
    small_dataset: bool,
) -> float:
    if small_dataset:
        return 0.0
    return 8.0 if is_consistent else 3.0


def _score_insight(
    *,
    classification: str,
    deviation_severity: str,
    sample_count: int,
    latest_iso: str | None,
    repeated_count: int = 1,
    is_consistent: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Compute a transparent, reproducible statistical priority score (not medical risk)."""
    dev_pts = _DEVIATION_WEIGHTS.get(deviation_severity, 0.0)
    class_pts = _CLASSIFICATION_BONUS.get(classification, 0.0)
    suff_pts = _compute_sufficiency_points(sample_count)
    rec_pts = _compute_recency_points(latest_iso)
    cons_pts = _compute_consistency_points(
        is_consistent=is_consistent,
        small_dataset=sample_count < 6,
    )
    rep_pts = min(10.0, max(0, repeated_count - 1) * 3.0)
    total = round(dev_pts + class_pts + suff_pts + rec_pts + cons_pts + rep_pts, 1)
    factors = {
        'statistical_deviation': dev_pts,
        'classification_weight': class_pts,
        'data_sufficiency': suff_pts,
        'recency': rec_pts,
        'historical_consistency': cons_pts,
        'repeated_observations': rep_pts,
        'total_score': total,
        'note': 'Statistical ranking for display ordering only — not a medical risk score.',
    }
    return total, factors


def _build_insight(
    *,
    category: str,
    metric_key: str,
    metric_label: str,
    unit: str,
    observation_period: dict[str, str | None],
    title: str,
    explanation: str,
    classification: str,
    deviation_severity: str,
    evidence: dict[str, Any],
    limitations: list[str],
    signature: str,
    generated_at: str,
    latest_iso: str | None = None,
    repeated_count: int = 1,
    is_consistent: bool = True,
    is_experimental: bool = False,
    is_actual_observation: bool = True,
    disclaimer: str = INSIGHT_DISCLAIMER,
) -> dict[str, Any]:
    sample_count = int(evidence.get('supporting_observations') or 0)
    priority_score, priority_factors = _score_insight(
        classification=classification,
        deviation_severity=deviation_severity,
        sample_count=sample_count,
        latest_iso=latest_iso,
        repeated_count=repeated_count,
        is_consistent=is_consistent,
    )
    period_label = observation_period.get('label') or ''
    fingerprint = _make_fingerprint(
        category=category,
        metric_key=metric_key,
        period_label=period_label,
        signature=signature,
    )
    return {
        'fingerprint': fingerprint,
        'category': category,
        'category_label': CATEGORY_LABELS.get(category, category),
        'metric_key': metric_key,
        'metric_label': metric_label,
        'unit': unit,
        'observation_period': observation_period,
        'observation_period_label': period_label,
        'title': title,
        'explanation': explanation,
        'classification': classification,
        'classification_label': CLASSIFICATION_LABELS.get(classification, classification),
        'deviation_severity': deviation_severity,
        'priority_score': priority_score,
        'priority_factors': priority_factors,
        'evidence': evidence,
        'limitations': limitations,
        'generated_at': generated_at,
        'disclaimer': disclaimer,
        'is_experimental': is_experimental,
        'is_actual_observation': is_actual_observation,
    }


def _deviation_from_pct(pct_change: float | None, *, sample_count: int) -> str:
    if pct_change is None or sample_count < 3:
        return 'none'
    magnitude = abs(pct_change)
    if magnitude >= 20.0:
        return 'high'
    if magnitude >= 10.0:
        return 'moderate'
    if magnitude >= 5.0:
        return 'low'
    return 'none'


def _deviation_from_robust_z(robust_z: float | None) -> str:
    if robust_z is None or not math.isfinite(robust_z):
        return 'low'
    mag = abs(robust_z)
    if mag >= 3.5:
        return 'high'
    if mag >= 2.5:
        return 'moderate'
    return 'low'


def _trend_insights(
    health_trends: dict[str, Any],
    generated_at: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    start_s = health_trends.get('start_date') or 'earliest'
    end_s = health_trends.get('end_date') or 'latest'
    period = {
        'label': f'{start_s} to {end_s}',
        'start_date': health_trends.get('start_date'),
        'end_date': health_trends.get('end_date'),
    }

    for metric in health_trends.get('metrics', []):
        rec_type = metric['record_type']
        unit = metric['unit']
        base_label = metric['label']
        for comp_key, comp in metric['components'].items():
            count = int(comp['measurement_count'])
            metric_key = _metric_key_for_component(rec_type, comp_key, unit)
            label = (
                f'{base_label} — {comp_key.capitalize()}'
                if len(metric['components']) > 1
                else base_label
            )
            direction = comp['direction']
            if count == 0:
                continue

            if direction == 'insufficient_data':
                min_pts = int(health_trends['thresholds']['minimum_points'])
                items.append(
                    _build_insight(
                        category='data_sufficiency',
                        metric_key=metric_key,
                        metric_label=label,
                        unit=unit,
                        observation_period=period,
                        title=f'More {label} entries needed for trend analysis',
                        explanation=(
                            f'Only {count} {label} ({unit}) measurement(s) were recorded in this period; '
                            f'at least {min_pts} are required to classify an increasing, decreasing, or stable trend.'
                        ),
                        classification='insufficient_data',
                        deviation_severity='none',
                        evidence={
                            'previous_baseline': None,
                            'current_value': _round_finite(comp.get('latest_value')),
                            'absolute_difference': _round_finite(comp.get('absolute_change')),
                            'percentage_difference': _round_finite(comp.get('percentage_change')),
                            'supporting_observations': count,
                            'required_observations': min_pts,
                            'method': 'OLS slope threshold',
                        },
                        limitations=[
                            f'Insufficient observations ({count} of {min_pts} minimum required).',
                        ],
                        signature=f'insufficient:{count}',
                        generated_at=generated_at,
                        latest_iso=comp.get('latest_recorded_at'),
                    )
                )
                continue

            abs_change = _round_finite(comp.get('absolute_change'))
            pct_change = _round_finite(comp.get('percentage_change'))
            slope = _round_finite(comp.get('slope_per_day'), digits=3)
            first_val = _round_finite(comp.get('first_value'))
            latest_val = _round_finite(comp.get('latest_value'))
            dev_severity = _deviation_from_pct(pct_change, sample_count=count)

            if direction == 'stable':
                classification = 'ordinary_observation'
                title = f'{label} measurements remained stable'
                explanation = (
                    f'Across {count} recorded observations, {label} ({unit}) remained statistically stable '
                    f'(first: {first_val} {unit}, latest: {latest_val} {unit}, OLS slope: {slope} {unit}/day).'
                )
            elif count < 6:
                classification = 'uncertain_pattern'
                title = f'Early {direction} pattern observed in {label}'
                explanation = (
                    f'Over {count} recorded observations, {label} ({unit}) showed an early {direction} '
                    f'statistical pattern from {first_val} to {latest_val} {unit} '
                    f'(slope: {slope} {unit}/day). More records are needed to confirm consistency.'
                )
            elif dev_severity in {'moderate', 'high'}:
                classification = 'significant_change'
                title = f'Notable {direction} historical trend in {label}'
                pct_note = f' ({pct_change:+.2f}%)' if pct_change is not None else ''
                explanation = (
                    f'Across {count} recorded observations, {label} ({unit}) changed from '
                    f'{first_val} to {latest_val} {unit} ({abs_change:+.2f} {unit}{pct_note}; '
                    f'OLS slope: {slope} {unit}/day). This describes historical variation only.'
                )
            else:
                classification = 'ordinary_observation'
                title = f'Gradual {direction} trend in {label}'
                explanation = (
                    f'Across {count} recorded observations, {label} ({unit}) moved gradually '
                    f'from {first_val} to {latest_val} {unit} (OLS slope: {slope} {unit}/day).'
                )

            limitations = [
                'Reflects your logged measurements only; unrecorded lifestyle or schedule changes are excluded.'
            ]
            if count < 10:
                limitations.append(
                    f'Small sample caveat: trend is based on {count} observations and may shift with new entries.'
                )
            if pct_change is None and first_val == 0:
                limitations.append('Percentage change omitted because the starting value is zero.')

            items.append(
                _build_insight(
                    category='trend',
                    metric_key=metric_key,
                    metric_label=label,
                    unit=unit,
                    observation_period=period,
                    title=title,
                    explanation=explanation,
                    classification=classification,
                    deviation_severity=dev_severity,
                    evidence={
                        'previous_baseline': first_val,
                        'current_value': latest_val,
                        'absolute_difference': abs_change,
                        'percentage_difference': pct_change,
                        'slope_per_day': slope,
                        'supporting_observations': count,
                        'method': 'OLS linear trend',
                    },
                    limitations=limitations,
                    signature=f'{direction}:{dev_severity}',
                    generated_at=generated_at,
                    latest_iso=comp.get('latest_recorded_at'),
                    is_consistent=count >= 6,
                )
            )
    return items


def _period_comparison_insights(
    period_comparisons: dict[str, Any],
    generated_at: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for window_key in ('weekly', 'monthly'):
        window = period_comparisons.get(window_key)
        if not window:
            continue
        curr_meta = window['current_period']
        prev_meta = window['previous_period']
        period_info = {
            'label': f"{window['window_label']} ({curr_meta['start_date']} to {curr_meta['end_date']})",
            'start_date': curr_meta['start_date'],
            'end_date': curr_meta['end_date'],
            'previous_start_date': prev_meta['start_date'],
            'previous_end_date': prev_meta['end_date'],
        }
        for metric in window['metrics']:
            status = metric['status']
            if status == 'no_data':
                continue
            metric_key = _metric_key_for_component(
                metric['record_type'],
                metric['component'],
                metric['unit'],
            )
            curr_n = int(metric['current_count'])
            prev_n = int(metric['previous_count'])
            total_n = curr_n + prev_n

            if status in {'missing_previous', 'missing_current'}:
                items.append(
                    _build_insight(
                        category='period_comparison',
                        metric_key=metric_key,
                        metric_label=metric['label'],
                        unit=metric['unit'],
                        observation_period=period_info,
                        title=f"{metric['label']}: incomplete {window_key} comparison",
                        explanation=metric['narrative'],
                        classification='insufficient_data',
                        deviation_severity='none',
                        evidence={
                            'previous_baseline': metric['previous_mean'],
                            'current_value': metric['current_mean'],
                            'absolute_difference': None,
                            'percentage_difference': None,
                            'previous_count': prev_n,
                            'current_count': curr_n,
                            'supporting_observations': total_n,
                            'method': f'{window_key.capitalize()} period mean',
                        },
                        limitations=list(metric['warnings']) + [
                            'A valid period comparison requires observations in both windows.'
                        ],
                        signature=f'{window_key}:{status}',
                        generated_at=generated_at,
                        latest_iso=curr_meta['end_date'],
                        is_consistent=False,
                    )
                )
                continue

            abs_change = metric['absolute_change']
            pct_change = metric['percentage_change']
            dev_severity = _deviation_from_pct(pct_change, sample_count=total_n)
            if dev_severity in {'moderate', 'high'} and curr_n >= 2 and prev_n >= 2:
                classification = 'significant_change'
                title = f"{metric['label']} shifted vs. previous {window_key.rstrip('ly')}"
            elif curr_n < 3 or prev_n < 3:
                classification = 'uncertain_pattern'
                title = f"{metric['label']} {window_key} comparison (small sample)"
            else:
                classification = 'ordinary_observation'
                title = f"{metric['label']} {window_key} comparison"

            items.append(
                _build_insight(
                    category='period_comparison',
                    metric_key=metric_key,
                    metric_label=metric['label'],
                    unit=metric['unit'],
                    observation_period=period_info,
                    title=title,
                    explanation=metric['narrative'],
                    classification=classification,
                    deviation_severity=dev_severity,
                    evidence={
                        'previous_baseline': metric['previous_mean'],
                        'current_value': metric['current_mean'],
                        'absolute_difference': abs_change,
                        'percentage_difference': pct_change,
                        'previous_count': prev_n,
                        'current_count': curr_n,
                        'supporting_observations': total_n,
                        'method': f'{window_key.capitalize()} period mean',
                    },
                    limitations=list(metric['warnings']) or [
                        'Reflects differences in logged averages only; sampling frequency may vary between windows.'
                    ],
                    signature=f'{window_key}:{dev_severity}',
                    generated_at=generated_at,
                    latest_iso=curr_meta['end_date'],
                    is_consistent=curr_n >= 3 and prev_n >= 3,
                )
            )
    return items


def _consistency_insights(
    health_insights: dict[str, Any],
    generated_at: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    period_info = {
        'label': f"{health_insights['start_date']} to {health_insights['end_date']}",
        'start_date': health_insights['start_date'],
        'end_date': health_insights['end_date'],
    }
    for entry in health_insights.get('consistency', []):
        count = int(entry['measurement_count'])
        if count < 2:
            continue
        median_gap = entry.get('median_gap_days')
        active_days = int(entry['active_days'])
        if median_gap is None or median_gap < 7.0:
            continue
        metric_key = _metric_key_for_component(
            entry['record_type'],
            'systolic' if entry['record_type'] == 'blood_pressure' else 'value',
            entry['unit'],
        )
        items.append(
            _build_insight(
                category='consistency',
                metric_key=metric_key,
                metric_label=entry['label'],
                unit=entry['unit'],
                observation_period=period_info,
                title=f"Irregular logging cadence for {entry['label']}",
                explanation=(
                    f"{entry['label']} ({entry['unit']}) was logged across {active_days} active day(s) "
                    f"with a median gap of {median_gap:.1f} days between entries. Long gaps reduce "
                    'trend and forecast reliability.'
                ),
                classification='uncertain_pattern',
                deviation_severity='low',
                evidence={
                    'previous_baseline': None,
                    'current_value': _round_finite(median_gap),
                    'absolute_difference': None,
                    'percentage_difference': None,
                    'active_days': active_days,
                    'supporting_observations': count,
                    'method': 'Median inter-record gap (days)',
                },
                limitations=[
                    'Irregular recording intervals can mask short-term changes and amplify estimation uncertainty.'
                ],
                signature='sparse_cadence',
                generated_at=generated_at,
                latest_iso=health_insights['end_date'],
                is_consistent=False,
            )
        )
    return items


def _correlation_insights(
    correlation_report: dict[str, Any],
    generated_at: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for pair in correlation_report.get('available_correlations', []):
        strength = pair['strength']
        if strength in {'very_weak', 'unavailable'}:
            continue
        coeff = pair['recommended_coefficient']
        method = pair['recommended_method']
        method_label = 'Spearman rank' if method == 'spearman' else 'Pearson linear'
        sample_n = int(pair['sample_size'])
        if strength in {'strong', 'very_strong'} and sample_n >= 10:
            dev_severity = 'moderate'
            classification = 'significant_change' if sample_n >= 15 else 'uncertain_pattern'
        elif pair.get('outlier_warning') or sample_n < 15:
            dev_severity = 'low'
            classification = 'uncertain_pattern'
        else:
            dev_severity = 'low'
            classification = 'ordinary_observation'

        period_info = {
            'label': f"{pair.get('start_date', '')} to {pair.get('end_date', '')}".strip(),
            'start_date': pair.get('start_date'),
            'end_date': pair.get('end_date'),
        }
        items.append(
            _build_insight(
                category='correlation',
                metric_key=f"{pair['metric_a_key']}__{pair['metric_b_key']}",
                metric_label=f"{pair['metric_a_label']} ↔ {pair['metric_b_label']}",
                unit='r/ρ',
                observation_period=period_info,
                title=(
                    f"{strength.replace('_', ' ').capitalize()} {pair['direction']} statistical association: "
                    f"{pair['metric_a_label']} & {pair['metric_b_label']}"
                ),
                explanation=pair['summary'],
                classification=classification,
                deviation_severity=dev_severity,
                evidence={
                    'previous_baseline': None,
                    'current_value': coeff,
                    'absolute_difference': None,
                    'percentage_difference': None,
                    'pearson_r': pair['pearson_r'],
                    'spearman_rho': pair['spearman_rho'],
                    'recommended_method': method_label,
                    'supporting_observations': sample_n,
                    'duplicate_days_aggregated': pair['duplicate_days_aggregated'],
                    'method': f'{method_label} (daily aggregated)',
                },
                limitations=list(pair['warnings']) + [CORRELATION_DISCLAIMER],
                signature=f"{pair['direction']}:{strength}",
                generated_at=generated_at,
                latest_iso=pair.get('end_date'),
                is_consistent=sample_n >= 15 and not pair.get('outlier_warning'),
                disclaimer=CORRELATION_DISCLAIMER,
            )
        )
    return items


def _ml_insights(
    ml_overview: dict[str, Any] | None,
    generated_at: str,
) -> list[dict[str, Any]]:
    if not ml_overview:
        return []
    items: list[dict[str, Any]] = []

    for metric in ml_overview.get('metrics', []):
        metric_key = metric['key']
        label = metric['label']
        unit = metric['unit']

        # Anomaly insights grounded in Isolation Forest + historical median/IQR baseline.
        anomaly = metric.get('anomaly') or {}
        if anomaly.get('available') and anomaly.get('anomaly_count', 0) > 0:
            top_obs = anomaly['observations'][0]
            count = int(anomaly['anomaly_count'])
            robust_z = top_obs.get('robust_z_score')
            dev_severity = _deviation_from_robust_z(robust_z)
            start_iso = (metric.get('start_recorded_at') or '')[:10]
            end_iso = (metric.get('end_recorded_at') or '')[:10]
            period_info = {
                'label': f'{start_iso} to {end_iso}' if (start_iso or end_iso) else 'Recorded history',
                'start_date': start_iso or None,
                'end_date': end_iso or None,
            }
            items.append(
                _build_insight(
                    category='anomaly',
                    metric_key=metric_key,
                    metric_label=label,
                    unit=unit,
                    observation_period=period_info,
                    title=(
                        f"{count} statistical outlier(s) in {label}"
                    ),
                    explanation=top_obs['explanation'],
                    classification='statistical_outlier',
                    deviation_severity=dev_severity,
                    evidence={
                        'previous_baseline': anomaly.get('median_baseline'),
                        'current_value': top_obs.get('value'),
                        'absolute_difference': top_obs.get('deviation_from_median'),
                        'percentage_difference': (
                            _round_finite(
                                (top_obs['deviation_from_median'] / abs(anomaly['median_baseline'])) * 100.0
                            )
                            if anomaly.get('median_baseline') not in (None, 0)
                            and top_obs.get('deviation_from_median') is not None
                            else None
                        ),
                        'iqr_baseline': anomaly.get('iqr'),
                        'robust_z_score': robust_z,
                        'anomaly_score': top_obs.get('anomaly_score'),
                        'supporting_observations': int(anomaly.get('observation_count') or 0),
                        'method': 'Isolation Forest + robust median/IQR baseline',
                        'model_version': anomaly.get('model_version'),
                    },
                    limitations=[
                        'Statistical outliers are unusual relative to your own past logs and are not automatically medical problems or emergencies.',
                        'Single readings can reflect measurement timing, device error, or unrecorded context.',
                    ],
                    signature=f"outlier:{top_obs.get('recorded_at', '')[:10]}",
                    generated_at=generated_at,
                    latest_iso=top_obs.get('recorded_at'),
                    repeated_count=count,
                    is_consistent=int(anomaly.get('observation_count') or 0) >= 12,
                    disclaimer=ml_overview.get('anomaly_disclaimer', INSIGHT_DISCLAIMER),
                )
            )

        # ML forecast reference insight (explicitly experimental and distinct from actuals).
        pred = metric.get('prediction') or {}
        if pred.get('predicted') and pred.get('predicted_points'):
            last_hist = (pred.get('historical_points') or [{}])[-1]
            final_est = pred['predicted_points'][-1]
            baseline_val = _round_finite(last_hist.get('value'))
            est_val = _round_finite(final_est.get('predicted_value'))
            abs_diff = (
                _round_finite(est_val - baseline_val)
                if est_val is not None and baseline_val is not None
                else None
            )
            pct_diff = (
                _round_finite((abs_diff / abs(baseline_val)) * 100.0)
                if abs_diff is not None and baseline_val not in (None, 0)
                else None
            )
            evaluation = pred.get('evaluation') or {}
            freshness = pred.get('freshness') or {}
            lims = [
                ml_overview.get('prediction_disclaimer', INSIGHT_DISCLAIMER),
                pred.get('interval_disclaimer', ''),
            ]
            if freshness.get('is_stale'):
                lims.append(freshness.get('note', 'Model may be outdated; retraining recommended.'))
            if evaluation.get('small_dataset_warning'):
                lims.append(evaluation.get('small_dataset_note', 'Small training dataset caveat.'))
            lims = [line for line in lims if line]

            period_info = {
                'label': f"Next {pred['horizon_days']} day(s) (experimental forecast)",
                'start_date': pred['predicted_points'][0]['prediction_date'],
                'end_date': final_est['prediction_date'],
            }
            items.append(
                _build_insight(
                    category='prediction',
                    metric_key=metric_key,
                    metric_label=label,
                    unit=unit,
                    observation_period=period_info,
                    title=f"Experimental {pred['horizon_days']}-day forecast reference for {label}",
                    explanation=(
                        f"Based on your local {pred.get('algorithm_label', 'ML model')} "
                        f"(v{pred.get('model_version')}), the {pred['horizon_days']}-day experimental "
                        f"estimate ends at {est_val} {unit} compared with the latest observed reading "
                        f"of {baseline_val} {unit}."
                    ),
                    classification='uncertain_pattern',
                    deviation_severity=_deviation_from_pct(
                        pct_diff,
                        sample_count=int(pred.get('training_observation_count') or 0),
                    ),
                    evidence={
                        'previous_baseline': baseline_val,
                        'current_value': est_val,
                        'absolute_difference': abs_diff,
                        'percentage_difference': pct_diff,
                        'supporting_observations': int(pred.get('training_observation_count') or 0),
                        'holdout_mae': evaluation.get('mae'),
                        'holdout_rmse': evaluation.get('rmse'),
                        'model_version': pred.get('model_version'),
                        'model_freshness': freshness.get('status'),
                        'method': pred.get('algorithm_label') or 'Local ML regression',
                    },
                    limitations=lims,
                    signature=f"forecast:{pred.get('model_version')}:{pred['horizon_days']}",
                    generated_at=generated_at,
                    latest_iso=last_hist.get('recorded_at'),
                    is_consistent=not freshness.get('is_stale', False),
                    is_experimental=True,
                    is_actual_observation=False,
                    disclaimer=ml_overview.get('prediction_disclaimer', INSIGHT_DISCLAIMER),
                )
            )

    return items


def build_personalized_insights(
    user: AbstractBaseUser,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    period: str = 'month',
    dataframe: pd.DataFrame | None = None,
    health_insights: dict[str, Any] | None = None,
    health_trends: dict[str, Any] | None = None,
    ml_overview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a local, explainable, owner-scoped bundle of personalized health insights."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to generate health insights.')

    generated_at = timezone.now().isoformat()
    shared_df = resolve_records_dataframe(
        user,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )

    if health_insights is None:
        health_insights = get_user_health_insights(
            user,
            start_date=start_date,
            end_date=end_date,
            period=period,
            dataframe=shared_df,
        )
    if health_trends is None:
        health_trends = get_user_health_trends(
            user,
            start_date=start_date,
            end_date=end_date,
            dataframe=shared_df,
        )
    if ml_overview is None:
        ml_overview = get_user_ml_overview(
            user,
            dataframe=shared_df,
        )

    period_comparisons = build_personalized_period_comparisons(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=shared_df,
    )
    correlations = analyze_metric_correlations(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=shared_df,
    )

    all_insights: list[dict[str, Any]] = []
    all_insights.extend(_ml_insights(ml_overview, generated_at))
    all_insights.extend(_trend_insights(health_trends, generated_at))
    all_insights.extend(_period_comparison_insights(period_comparisons, generated_at))
    all_insights.extend(_correlation_insights(correlations, generated_at))
    all_insights.extend(_consistency_insights(health_insights, generated_at))

    # Deduplicate by fingerprint (keep highest priority score).
    deduped: dict[str, dict[str, Any]] = {}
    for item in all_insights:
        fp = item['fingerprint']
        if fp not in deduped or item['priority_score'] > deduped[fp]['priority_score']:
            deduped[fp] = item

    prioritized = sorted(
        deduped.values(),
        key=lambda item: (item['priority_score'], item['evidence'].get('supporting_observations') or 0),
        reverse=True,
    )

    category_counts: dict[str, int] = {}
    classification_counts: dict[str, int] = {}
    for item in prioritized:
        cat = item['category']
        cls = item['classification']
        category_counts[cat] = category_counts.get(cat, 0) + 1
        classification_counts[cls] = classification_counts.get(cls, 0) + 1

    return {
        'generated_at': generated_at,
        'insights': prioritized,
        'top_insights': prioritized[:8],
        'total_count': len(prioritized),
        'category_counts': category_counts,
        'classification_counts': classification_counts,
        'period_comparisons': period_comparisons,
        'correlations': correlations,
        'disclaimer': INSIGHT_DISCLAIMER,
        'correlation_disclaimer': CORRELATION_DISCLAIMER,
        'category_labels': CATEGORY_LABELS,
        'classification_labels': CLASSIFICATION_LABELS,
    }


def sync_user_insights(
    user: AbstractBaseUser,
    bundle: dict[str, Any],
) -> int:
    """Persist minimal owner-scoped insight summaries into HealthInsightRecord.

    Preserves existing user status (reviewed/dismissed) across refreshes and increments
    occurrence_count only when a fingerprint is re-observed on a new update.
    """
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to save health insights.')

    from ai_engine.models import HealthInsightRecord

    now = timezone.now()
    persisted = 0
    for item in bundle.get('insights', [])[:MAX_PERSISTED_INSIGHTS_PER_SYNC]:
        existing = HealthInsightRecord.objects.filter(
            user=user,
            fingerprint=item['fingerprint'],
        ).first()
        if existing is None:
            HealthInsightRecord.objects.create(
                user=user,
                fingerprint=item['fingerprint'],
                category=item['category'],
                metric_key=item['metric_key'],
                metric_label=item['metric_label'][:120],
                unit=item.get('unit', '')[:16],
                classification=item['classification'],
                deviation_severity=item['deviation_severity'],
                priority_score=item['priority_score'],
                observation_period_label=item.get('observation_period_label', '')[:120],
                title=item['title'][:200],
                explanation=item['explanation'],
                evidence=item['evidence'],
                limitations=item['limitations'],
                status=HealthInsightRecord.Status.ACTIVE,
                occurrence_count=1,
                generated_at=now,
                last_seen_at=now,
            )
            persisted += 1
        else:
            existing.priority_score = item['priority_score']
            existing.deviation_severity = item['deviation_severity']
            existing.explanation = item['explanation']
            existing.evidence = item['evidence']
            existing.limitations = item['limitations']
            existing.last_seen_at = now
            if existing.status == HealthInsightRecord.Status.ACTIVE:
                existing.occurrence_count += 1
            existing.save(
                update_fields=[
                    'priority_score',
                    'deviation_severity',
                    'explanation',
                    'evidence',
                    'limitations',
                    'last_seen_at',
                    'occurrence_count',
                ]
            )
    return persisted
