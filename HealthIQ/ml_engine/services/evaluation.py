import math
from typing import Any

import numpy as np
from django.utils import timezone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .constants import (
    INTERVAL_DISCLAIMER,
    MIN_TEST_SAMPLES_FOR_R2,
    MIN_TEST_SAMPLES_FOR_UNCERTAINTY,
    SMALL_DATASET_LIMITATION,
    SMALL_DATASET_WARNING_THRESHOLD,
    SYNTHETIC_BENCHMARK_LIMITATION,
)


def _round_finite(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    rounded = round(numeric, digits)
    return 0.0 if rounded == 0.0 else rounded


def _pct_improvement(baseline_error: float, model_error: float) -> float | None:
    if not math.isfinite(baseline_error) or baseline_error <= 1e-12:
        return None
    return _round_finite(((baseline_error - model_error) / baseline_error) * 100.0, digits=2)


def evaluate_regression_predictions(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_train: np.ndarray,
    lag_1_test: np.ndarray,
    model_version: str | None = None,
    metric_unit: str | None = None,
    evaluated_at: str | None = None,
) -> dict[str, Any]:
    """Evaluate regression forecasts against held-out chronological targets and baselines."""
    y_test_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    y_train_arr = np.asarray(y_train, dtype=float)
    lag_1_arr = np.asarray(lag_1_test, dtype=float)

    n_test = int(y_test_arr.size)
    n_train = int(y_train_arr.size)
    total_eval_samples = n_train + n_test
    if n_test == 0 or y_pred_arr.size != n_test or lag_1_arr.size != n_test:
        raise ValueError('Test predictions and baseline arrays must be non-empty and aligned.')
    if not (
        np.all(np.isfinite(y_test_arr))
        and np.all(np.isfinite(y_pred_arr))
        and np.all(np.isfinite(y_train_arr))
        and np.all(np.isfinite(lag_1_arr))
    ):
        raise ValueError('Evaluation inputs must contain only finite numbers.')

    mae = float(mean_absolute_error(y_test_arr, y_pred_arr))
    rmse = float(math.sqrt(mean_squared_error(y_test_arr, y_pred_arr)))

    if n_test >= MIN_TEST_SAMPLES_FOR_R2 and float(np.var(y_test_arr)) > 1e-12:
        r2_val: float | None = float(r2_score(y_test_arr, y_pred_arr))
        r2_appropriate = True
        r2_note = None
    else:
        r2_val = None
        r2_appropriate = False
        r2_note = (
            'R² is not reported when fewer than 2 test observations exist or '
            'held-out target values are constant.'
        )

    # Naive persistence baseline: predict y_t = y_{t-1} (lag_1).
    persistence_mae = float(mean_absolute_error(y_test_arr, lag_1_arr))
    persistence_rmse = float(math.sqrt(mean_squared_error(y_test_arr, lag_1_arr)))

    # Training mean baseline: predict constant mean(y_train).
    train_mean = float(np.mean(y_train_arr))
    mean_baseline_preds = np.full(shape=n_test, fill_value=train_mean, dtype=float)
    mean_mae = float(mean_absolute_error(y_test_arr, mean_baseline_preds))
    mean_rmse = float(math.sqrt(mean_squared_error(y_test_arr, mean_baseline_preds)))

    if n_test >= MIN_TEST_SAMPLES_FOR_UNCERTAINTY:
        residuals = y_test_arr - y_pred_arr
        residual_std_raw = float(np.std(residuals, ddof=1))
        rounded_residual_std = _round_finite(residual_std_raw)
        residual_std: float | None = (
            rounded_residual_std
            if rounded_residual_std is not None and rounded_residual_std > 0.0
            else None
        )
        uncertainty_note = (
            'Empirical 95% residual interval (+/- 1.96 * holdout residual SD * sqrt(step)). '
            'Not a clinical confidence interval.'
            if residual_std is not None
            else 'Prediction interval unavailable because holdout residuals have zero spread.'
        )
    else:
        residual_std = None
        uncertainty_note = (
            f'Prediction interval omitted: at least {MIN_TEST_SAMPLES_FOR_UNCERTAINTY} '
            'held-out test observations are required.'
        )

    beats_persistence = mae < persistence_mae
    beats_mean = mae < mean_mae
    beats_persistence_rmse = rmse < persistence_rmse
    beats_mean_rmse = rmse < mean_rmse
    if beats_persistence and beats_mean:
        readiness_status = 'experimental_outperforms_baselines'
        readiness_label = 'Experimental — outperforms persistence & mean baselines on holdout'
    elif beats_mean:
        readiness_status = 'experimental_beats_mean_only'
        readiness_label = 'Experimental — outperforms mean baseline only (not persistence)'
    else:
        readiness_status = 'experimental_below_baseline'
        readiness_label = 'Experimental — did not outperform simple baseline on holdout'

    small_dataset_warning = total_eval_samples < SMALL_DATASET_WARNING_THRESHOLD
    eval_timestamp = evaluated_at or timezone.now().isoformat()

    baseline_comparison = [
        {
            'name': 'Trained model',
            'key': 'model',
            'mae': _round_finite(mae),
            'rmse': _round_finite(rmse),
            'mae_delta_vs_model': 0.0,
            'mae_improvement_pct': None,
            'is_model': True,
            'outperformed_by_model': None,
        },
        {
            'name': 'Persistence baseline (last observed value)',
            'key': 'persistence',
            'mae': _round_finite(persistence_mae),
            'rmse': _round_finite(persistence_rmse),
            'mae_delta_vs_model': _round_finite(mae - persistence_mae),
            'mae_improvement_pct': _pct_improvement(persistence_mae, mae),
            'is_model': False,
            'outperformed_by_model': beats_persistence,
        },
        {
            'name': 'Mean baseline (training average)',
            'key': 'mean',
            'mae': _round_finite(mean_mae),
            'rmse': _round_finite(mean_rmse),
            'mae_delta_vs_model': _round_finite(mae - mean_mae),
            'mae_improvement_pct': _pct_improvement(mean_mae, mae),
            'is_model': False,
            'outperformed_by_model': beats_mean,
        },
    ]

    return {
        'validation_method': 'chronological_holdout',
        'evaluated_at': eval_timestamp,
        'model_version': model_version,
        'metric_unit': metric_unit,
        'train_sample_count': n_train,
        'test_sample_count': n_test,
        'mae': _round_finite(mae),
        'rmse': _round_finite(rmse),
        'r2': _round_finite(r2_val),
        'r2_appropriate': r2_appropriate,
        'r2_note': r2_note,
        'baseline_persistence_mae': _round_finite(persistence_mae),
        'baseline_persistence_rmse': _round_finite(persistence_rmse),
        'baseline_mean_mae': _round_finite(mean_mae),
        'baseline_mean_rmse': _round_finite(mean_rmse),
        'mae_vs_persistence_delta': _round_finite(mae - persistence_mae),
        'mae_vs_persistence_pct': _pct_improvement(persistence_mae, mae),
        'rmse_vs_persistence_delta': _round_finite(rmse - persistence_rmse),
        'mae_vs_mean_delta': _round_finite(mae - mean_mae),
        'mae_vs_mean_pct': _pct_improvement(mean_mae, mae),
        'rmse_vs_mean_delta': _round_finite(rmse - mean_rmse),
        'beats_persistence_baseline': beats_persistence,
        'beats_mean_baseline': beats_mean,
        'beats_persistence_rmse': beats_persistence_rmse,
        'beats_mean_rmse': beats_mean_rmse,
        'baseline_comparison': baseline_comparison,
        'residual_std': residual_std,
        'uncertainty_justified': residual_std is not None,
        'uncertainty_note': uncertainty_note,
        'interval_disclaimer': INTERVAL_DISCLAIMER,
        'small_dataset_warning': small_dataset_warning,
        'small_dataset_note': (
            SMALL_DATASET_LIMITATION
            if small_dataset_warning
            else 'Evaluation still reflects personal historical records only and is not clinically validated.'
        ),
        'synthetic_benchmark_note': SYNTHETIC_BENCHMARK_LIMITATION,
        'readiness_status': readiness_status,
        'readiness_label': readiness_label,
        # Never mark a model production-ready solely because evaluation metrics are good.
        'is_production_ready': False,
        'is_medically_validated': False,
    }
