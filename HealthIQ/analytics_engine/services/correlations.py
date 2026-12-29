import math
from datetime import date, datetime
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError
from scipy.stats import pearsonr, spearmanr

from .insights import _localize_records
from .metrics import filter_valid_metric_records
from .multi_metric import METRIC_SERIES_SPECS
from .records import get_user_records_dataframe, resolve_records_dataframe

MIN_CORRELATION_SAMPLES = 6
SMALL_CORRELATION_SAMPLE_THRESHOLD = 15
METHOD_DIVERGENCE_THRESHOLD = 0.25

CORRELATION_DISCLAIMER = (
    'Statistical correlations measure whether two recorded metrics moved together '
    'on the same dates in your history. Correlation does not imply causation and '
    'does not mean one metric caused changes in another.'
)


def _round_finite(value: float | None, digits: int = 4) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    rounded = round(numeric, digits)
    return 0.0 if rounded == 0.0 else rounded


def _count_iqr_outliers(values: np.ndarray) -> int:
    if values.size < 4:
        return 0
    q25, q75 = np.percentile(values, [25, 75])
    iqr = float(q75 - q25)
    if iqr <= 1e-12:
        return 0
    lower = float(q25 - 1.5 * iqr)
    upper = float(q75 + 1.5 * iqr)
    return int(np.sum((values < lower) | (values > upper)))


def _classify_strength(coeff: float | None) -> str:
    if coeff is None or not math.isfinite(coeff):
        return 'unavailable'
    magnitude = abs(coeff)
    if magnitude < 0.2:
        return 'very_weak'
    if magnitude < 0.4:
        return 'weak'
    if magnitude < 0.6:
        return 'moderate'
    if magnitude < 0.8:
        return 'strong'
    return 'very_strong'


def _classify_direction(coeff: float | None) -> str:
    if coeff is None or not math.isfinite(coeff):
        return 'unavailable'
    if abs(coeff) < 0.2:
        return 'none'
    return 'positive' if coeff > 0 else 'negative'


def _daily_aggregated_series(
    localized_df: pd.DataFrame,
    series_key: str,
) -> tuple[pd.Series, int]:
    """Aggregate one metric to one deterministic value per local calendar date.

    Averaging repeated same-day measurements prevents duplicate entries from
    inflating sample size or creating misleading correlation coefficients.
    """
    spec = METRIC_SERIES_SPECS[series_key]
    filtered = filter_valid_metric_records(
        localized_df,
        spec['record_type'],
        spec['unit'],
    )
    if filtered.empty:
        return pd.Series(dtype=float, name=series_key), 0

    values = pd.to_numeric(filtered[spec['value_column']], errors='coerce')
    finite_mask = np.isfinite(values.to_numpy(dtype=float))
    clean = pd.DataFrame(
        {
            'local_date': filtered.loc[finite_mask, '_local_date'].to_numpy(),
            'value': values.loc[finite_mask].to_numpy(dtype=float),
        }
    )
    if clean.empty:
        return pd.Series(dtype=float, name=series_key), 0

    counts = clean.groupby('local_date', sort=True)['value'].size()
    duplicate_days = int((counts > 1).sum())
    daily_means = clean.groupby('local_date', sort=True)['value'].mean()
    daily_means.name = series_key
    return daily_means, duplicate_days


def _compute_pair_correlation(
    localized_df: pd.DataFrame,
    key_a: str,
    key_b: str,
    *,
    min_samples: int,
) -> dict[str, Any]:
    spec_a = METRIC_SERIES_SPECS[key_a]
    spec_b = METRIC_SERIES_SPECS[key_b]

    series_a, dup_days_a = _daily_aggregated_series(localized_df, key_a)
    series_b, dup_days_b = _daily_aggregated_series(localized_df, key_b)

    aligned = pd.concat([series_a, series_b], axis=1, join='inner').dropna()
    sample_size = len(aligned)
    duplicate_days_total = dup_days_a + dup_days_b

    base = {
        'metric_a_key': key_a,
        'metric_a_label': spec_a['label'],
        'metric_a_unit': spec_a['unit'],
        'metric_b_key': key_b,
        'metric_b_label': spec_b['label'],
        'metric_b_unit': spec_b['unit'],
        'sample_size': sample_size,
        'minimum_samples': min_samples,
        'duplicate_days_aggregated': duplicate_days_total,
        'small_dataset_warning': sample_size < SMALL_CORRELATION_SAMPLE_THRESHOLD,
        'disclaimer': CORRELATION_DISCLAIMER,
    }

    if sample_size < min_samples:
        missing = max(0, min_samples - sample_size)
        return {
            **base,
            'status': 'insufficient_data',
            'available': False,
            'pearson_r': None,
            'pearson_p_value': None,
            'spearman_rho': None,
            'spearman_p_value': None,
            'recommended_method': None,
            'recommended_coefficient': None,
            'strength': 'unavailable',
            'direction': 'unavailable',
            'outlier_count_a': 0,
            'outlier_count_b': 0,
            'outlier_warning': False,
            'method_divergence': False,
            'summary': (
                f'Insufficient overlapping days between {spec_a["label"]} and '
                f'{spec_b["label"]}: {sample_size} shared day(s) available, '
                f'minimum {min_samples} required ({missing} more needed).'
            ),
            'warnings': [
                f'At least {min_samples} shared calendar dates are required before estimating correlation.'
            ],
        }

    vals_a = aligned[key_a].to_numpy(dtype=float)
    vals_b = aligned[key_b].to_numpy(dtype=float)

    if float(np.std(vals_a)) <= 1e-12 or float(np.std(vals_b)) <= 1e-12:
        return {
            **base,
            'status': 'zero_variance',
            'available': False,
            'pearson_r': None,
            'pearson_p_value': None,
            'spearman_rho': None,
            'spearman_p_value': None,
            'recommended_method': None,
            'recommended_coefficient': None,
            'strength': 'unavailable',
            'direction': 'unavailable',
            'outlier_count_a': 0,
            'outlier_count_b': 0,
            'outlier_warning': False,
            'method_divergence': False,
            'summary': (
                f'Correlation unavailable because {spec_a["label"]} or '
                f'{spec_b["label"]} remained constant across the {sample_size} shared day(s).'
            ),
            'warnings': ['Constant values have zero variance; correlation is mathematically undefined.'],
        }

    p_res = pearsonr(vals_a, vals_b)
    s_res = spearmanr(vals_a, vals_b)

    pearson_r = _round_finite(float(p_res.statistic))
    pearson_p = _round_finite(float(p_res.pvalue))
    spearman_rho = _round_finite(float(s_res.statistic))
    spearman_p = _round_finite(float(s_res.pvalue))

    outlier_count_a = _count_iqr_outliers(vals_a)
    outlier_count_b = _count_iqr_outliers(vals_b)
    outlier_warning = (outlier_count_a + outlier_count_b) > 0
    method_divergence = (
        pearson_r is not None
        and spearman_rho is not None
        and abs(pearson_r - spearman_rho) >= METHOD_DIVERGENCE_THRESHOLD
    )

    if outlier_warning or method_divergence or sample_size < SMALL_CORRELATION_SAMPLE_THRESHOLD:
        recommended_method = 'spearman'
        recommended_coeff = spearman_rho
    else:
        recommended_method = 'pearson'
        recommended_coeff = pearson_r

    strength = _classify_strength(recommended_coeff)
    direction = _classify_direction(recommended_coeff)

    warnings: list[str] = []
    if sample_size < SMALL_CORRELATION_SAMPLE_THRESHOLD:
        warnings.append(
            f'Small sample warning: based on only {sample_size} shared calendar day(s); '
            'correlations can fluctuate substantially with a few new entries.'
        )
    if outlier_warning:
        warnings.append(
            f'Outlier-aware note: detected {outlier_count_a + outlier_count_b} potential '
            'IQR outlier day(s); Spearman rank correlation is highlighted because it is less sensitive to extremes.'
        )
    if method_divergence:
        warnings.append(
            f'Pearson ({pearson_r}) and Spearman ({spearman_rho}) differ notably, '
            'suggesting a non-linear pattern or outlier influence.'
        )
    if duplicate_days_total > 0:
        warnings.append(
            f'Repeated same-day entries on {duplicate_days_total} day-metric instance(s) '
            'were averaged to avoid inflating sample size.'
        )

    strength_text = strength.replace('_', ' ')
    method_label = 'Spearman rank' if recommended_method == 'spearman' else 'Pearson linear'
    if direction == 'none':
        summary = (
            f'No notable linear/monotonic association ({strength_text}, {method_label} = '
            f'{recommended_coeff}) was observed between {spec_a["label"]} and {spec_b["label"]} '
            f'across {sample_size} shared day(s).'
        )
    else:
        summary = (
            f'A {strength_text} {direction} statistical association ({method_label} = '
            f'{recommended_coeff}) was observed between {spec_a["label"]} and {spec_b["label"]} '
            f'across {sample_size} shared day(s). This does not imply causation.'
        )

    return {
        **base,
        'status': 'ok',
        'available': True,
        'start_date': aligned.index.min().isoformat(),
        'end_date': aligned.index.max().isoformat(),
        'pearson_r': pearson_r,
        'pearson_p_value': pearson_p,
        'spearman_rho': spearman_rho,
        'spearman_p_value': spearman_p,
        'recommended_method': recommended_method,
        'recommended_coefficient': recommended_coeff,
        'strength': strength,
        'direction': direction,
        'outlier_count_a': outlier_count_a,
        'outlier_count_b': outlier_count_b,
        'outlier_warning': outlier_warning,
        'method_divergence': method_divergence,
        'summary': summary,
        'warnings': warnings,
    }


def analyze_metric_correlations(
    user: AbstractBaseUser,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    series_keys: list[str] | tuple[str, ...] | None = None,
    dataframe: pd.DataFrame | None = None,
    min_samples: int = MIN_CORRELATION_SAMPLES,
) -> dict[str, Any]:
    """Compute owner-isolated, duplicate-safe Pearson and Spearman metric correlations."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required for correlation analysis.')
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 3:
        raise ValidationError('min_samples must be an integer of at least 3.')

    keys = list(series_keys) if series_keys is not None else list(METRIC_SERIES_SPECS.keys())
    invalid = [key for key in keys if key not in METRIC_SERIES_SPECS]
    if invalid:
        raise ValidationError(f'Unsupported metric series key(s): {", ".join(map(str, invalid))}.')

    resolved = resolve_records_dataframe(
        user,
        start_date=start_date,
        end_date=end_date,
        dataframe=dataframe,
        fetcher=get_user_records_dataframe,
    )
    localized = _localize_records(resolved)

    all_pairs: list[dict[str, Any]] = []
    available_pairs: list[dict[str, Any]] = []

    for key_a, key_b in combinations(keys, 2):
        # Never correlate °C against °F (two representations of the same measurement type).
        if {key_a, key_b} == {'body_temperature:value:c', 'body_temperature:value:f'}:
            continue
        result = _compute_pair_correlation(
            localized,
            key_a,
            key_b,
            min_samples=min_samples,
        )
        all_pairs.append(result)
        if result['available']:
            available_pairs.append(result)

    available_pairs.sort(
        key=lambda item: abs(float(item['recommended_coefficient'] or 0.0)),
        reverse=True,
    )

    return {
        'minimum_samples': min_samples,
        'small_dataset_threshold': SMALL_CORRELATION_SAMPLE_THRESHOLD,
        'total_pairs_evaluated': len(all_pairs),
        'available_pair_count': len(available_pairs),
        'available_correlations': available_pairs,
        'all_pairs': all_pairs,
        'disclaimer': CORRELATION_DISCLAIMER,
    }
