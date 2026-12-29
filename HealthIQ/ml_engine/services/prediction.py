from datetime import datetime, timedelta
import math
from typing import Any

import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError

from ml_engine.storage import UnsafeModelStoragePath

from .constants import (
    ALGORITHM_LABELS,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    DEFAULT_PREDICTION_HORIZON_DAYS,
    EXPERIMENTAL_PREDICTION_DISCLAIMER,
    INTERVAL_DISCLAIMER,
    MAX_ACTUAL_VS_PREDICTED_POINTS,
    MAX_PREDICTION_HORIZON_DAYS,
    MIN_OBSERVATIONS_LINEAR,
    MIN_PREDICTION_HORIZON_DAYS,
    MODEL_LIMITATIONS,
    MODEL_STATUS_RETIRED,
)
from .dataset import prepare_metric_dataset, validate_metric_key
from .features import (
    CAUSAL_FEATURE_NAMES,
    build_causal_regression_features,
    build_single_step_feature_row,
)
from .persistence import (
    UnsafeModelArtifactError,
    check_model_compatibility,
    check_model_freshness,
    list_user_model_statuses,
    load_model_artifact,
)


def validate_horizon_days(horizon_days: int) -> int:
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int):
        raise ValidationError('Prediction horizon must be a whole number of days.')
    if not MIN_PREDICTION_HORIZON_DAYS <= horizon_days <= MAX_PREDICTION_HORIZON_DAYS:
        raise ValidationError(
            f'Prediction horizon must be between {MIN_PREDICTION_HORIZON_DAYS} '
            f'and {MAX_PREDICTION_HORIZON_DAYS} days.'
        )
    return horizon_days


def _select_trained_algorithm(
    user: AbstractBaseUser,
    metric_key: str,
    requested_algorithm: str | None,
) -> tuple[str | None, str | None]:
    """Return (chosen_algorithm, lifecycle_hint) without silently selecting retired models."""
    if requested_algorithm is not None:
        if requested_algorithm not in {ALGORITHM_LINEAR_REGRESSION, ALGORITHM_RANDOM_FOREST}:
            raise ValidationError(f'Unsupported prediction algorithm "{requested_algorithm}".')
        statuses = list_user_model_statuses(user).get(metric_key, {})
        info = statuses.get(requested_algorithm, {})
        return requested_algorithm, info.get('lifecycle_status')

    statuses = list_user_model_statuses(user).get(metric_key, {})
    rf_info = statuses.get(ALGORITHM_RANDOM_FOREST, {})
    lr_info = statuses.get(ALGORITHM_LINEAR_REGRESSION, {})
    rf_usable = bool(rf_info.get('trained')) and rf_info.get('lifecycle_status') == 'active'
    lr_usable = bool(lr_info.get('trained')) and lr_info.get('lifecycle_status') == 'active'
    if rf_usable and lr_usable:
        rf_mae = (rf_info.get('evaluation') or {}).get('mae')
        lr_mae = (lr_info.get('evaluation') or {}).get('mae')
        if rf_mae is not None and lr_mae is not None and rf_mae <= lr_mae:
            return ALGORITHM_RANDOM_FOREST, 'active'
        return ALGORITHM_LINEAR_REGRESSION, 'active'
    if rf_usable:
        return ALGORITHM_RANDOM_FOREST, 'active'
    if lr_usable:
        return ALGORITHM_LINEAR_REGRESSION, 'active'

    # Fall back to reporting any incompatible/corrupted/retired status cleanly.
    for candidate in (ALGORITHM_RANDOM_FOREST, ALGORITHM_LINEAR_REGRESSION):
        info = statuses.get(candidate, {})
        if info.get('lifecycle_status') in {'incompatible', 'corrupted'}:
            return candidate, info.get('lifecycle_status')
    if (
        rf_info.get('lifecycle_status') == MODEL_STATUS_RETIRED
        or lr_info.get('lifecycle_status') == MODEL_STATUS_RETIRED
    ):
        return None, MODEL_STATUS_RETIRED
    return None, None


def _compute_actual_vs_predicted(
    dataset_df: pd.DataFrame,
    estimator,
    metadata: dict[str, Any],
    unit: str,
) -> list[dict[str, Any]]:
    """Compute live owner-scoped holdout actual vs. predicted rows without storing raw data in artifacts."""
    train_cutoff_raw = metadata.get('train_cutoff_at')
    if not isinstance(train_cutoff_raw, str) or len(dataset_df) < 2:
        return []
    try:
        train_cutoff = pd.Timestamp(train_cutoff_raw)
        if train_cutoff.tzinfo is None:
            train_cutoff = train_cutoff.tz_localize('UTC')
        else:
            train_cutoff = train_cutoff.tz_convert('UTC')
        X_all, y_all, ts_all, _ = build_causal_regression_features(dataset_df)
    except (ValueError, ValidationError):
        return []

    holdout_mask = ts_all > train_cutoff
    if not holdout_mask.any():
        return []

    X_holdout = X_all.loc[holdout_mask, list(CAUSAL_FEATURE_NAMES)]
    y_holdout = y_all.loc[holdout_mask].to_numpy(dtype=float)
    ts_holdout = ts_all.loc[holdout_mask].reset_index(drop=True)

    try:
        preds = estimator.predict(X_holdout)
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for idx in range(len(ts_holdout)):
        actual = float(y_holdout[idx])
        predicted = float(preds[idx])
        if not (math.isfinite(actual) and math.isfinite(predicted)):
            continue
        rows.append(
            {
                'recorded_at': ts_holdout.iloc[idx].isoformat(),
                'actual_value': round(actual, 2),
                'predicted_value': round(predicted, 2),
                'residual': round(actual - predicted, 2),
                'unit': unit,
                'is_holdout': True,
            }
        )
    return rows[-MAX_ACTUAL_VS_PREDICTED_POINTS:]


def _base_unavailable_response(
    *,
    status: str,
    spec,
    algorithm: str | None,
    horizon: int,
    message: str,
    historical_points: list[dict[str, Any]],
    required_observations: int | None = None,
    available_observations: int | None = None,
    model_version: str | None = None,
    evaluation: dict[str, Any] | None = None,
    freshness: dict[str, Any] | None = None,
    compatibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        'status': status,
        'predicted': False,
        'metric_key': spec.key,
        'metric_label': spec.label,
        'unit': spec.unit,
        'algorithm': algorithm,
        'algorithm_label': ALGORITHM_LABELS.get(algorithm) if algorithm else None,
        'model_version': model_version,
        'horizon_days': horizon,
        'message': message,
        'required_observations': required_observations,
        'available_observations': available_observations,
        'historical_points': historical_points,
        'predicted_points': [],
        'actual_vs_predicted': [],
        'evaluation': evaluation,
        'freshness': freshness,
        'compatibility': compatibility,
        'uncertainty_available': False,
        'is_clinical_confidence_interval': False,
        'interval_disclaimer': INTERVAL_DISCLAIMER,
        'is_experimental_estimate': True,
        'disclaimer': EXPERIMENTAL_PREDICTION_DISCLAIMER,
        'limitations': list(MODEL_LIMITATIONS),
    }


def predict_metric_trend(
    user: AbstractBaseUser,
    metric_key: str,
    *,
    algorithm: str | None = None,
    horizon_days: int = DEFAULT_PREDICTION_HORIZON_DAYS,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate experimental forward trend estimates with full reliability & schema checks."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to generate predictions.')

    spec = validate_metric_key(metric_key)
    horizon = validate_horizon_days(horizon_days)
    dataset = prepare_metric_dataset(user, metric_key, dataframe=dataframe)

    historical_points = [
        {
            'recorded_at': row.recorded_at.isoformat(),
            'value': round(float(row.value), 4),
            'is_estimate': False,
        }
        for row in dataset.dataframe.itertuples(index=False)
    ]

    if dataset.observation_count < MIN_OBSERVATIONS_LINEAR:
        return _base_unavailable_response(
            status='insufficient_data',
            spec=spec,
            algorithm=algorithm,
            horizon=horizon,
            message=dataset.sufficiency[ALGORITHM_LINEAR_REGRESSION]['reason'],
            historical_points=historical_points,
            required_observations=MIN_OBSERVATIONS_LINEAR,
            available_observations=dataset.observation_count,
        )

    chosen_algorithm, lifecycle_hint = _select_trained_algorithm(user, spec.key, algorithm)
    if chosen_algorithm is None:
        if lifecycle_hint == MODEL_STATUS_RETIRED:
            return _base_unavailable_response(
                status='model_retired',
                spec=spec,
                algorithm=None,
                horizon=horizon,
                message=(
                    f'All previously active models for {spec.label} have been retired. '
                    'Train a new model or roll back to a verified version to generate estimates.'
                ),
                historical_points=historical_points,
                required_observations=MIN_OBSERVATIONS_LINEAR,
                available_observations=dataset.observation_count,
            )
        return _base_unavailable_response(
            status='model_not_trained',
            spec=spec,
            algorithm=None,
            horizon=horizon,
            message=(
                f'No trained model is saved for {spec.label}. '
                'Train a model first to generate experimental estimates.'
            ),
            historical_points=historical_points,
            required_observations=MIN_OBSERVATIONS_LINEAR,
            available_observations=dataset.observation_count,
        )

    if lifecycle_hint == MODEL_STATUS_RETIRED and algorithm is not None:
        return _base_unavailable_response(
            status='model_retired',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message=(
                f'The active {ALGORITHM_LABELS[chosen_algorithm]} model for {spec.label} '
                'has been retired. Train a new model or roll back to a verified version.'
            ),
            historical_points=historical_points,
            required_observations=MIN_OBSERVATIONS_LINEAR,
            available_observations=dataset.observation_count,
        )

    try:
        estimator, metadata = load_model_artifact(
            user,
            metric_key=spec.key,
            algorithm=chosen_algorithm,
        )
    except FileNotFoundError:
        return _base_unavailable_response(
            status='model_not_trained',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message=(
                f'No active {ALGORITHM_LABELS[chosen_algorithm]} artifact exists '
                f'for {spec.label}.'
            ),
            historical_points=historical_points,
            required_observations=MIN_OBSERVATIONS_LINEAR,
            available_observations=dataset.observation_count,
        )
    except (UnsafeModelArtifactError, UnsafeModelStoragePath) as error:
        err_text = str(error)
        lowered = err_text.lower()
        if 'compatibility' in lowered or 'schema' in lowered or 'mismatch' in lowered:
            fail_status = 'model_incompatible'
        elif 'deserialization' in lowered:
            fail_status = 'model_load_failed'
        else:
            fail_status = 'artifact_rejected'
        return _base_unavailable_response(
            status=fail_status,
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message=f'Saved model artifact could not be safely used: {err_text}',
            historical_points=historical_points,
            required_observations=MIN_OBSERVATIONS_LINEAR,
            available_observations=dataset.observation_count,
        )
    except Exception:
        return _base_unavailable_response(
            status='model_load_failed',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message=(
                'The saved model artifact failed to load safely. '
                'Retrain the model or roll back to a previously verified version.'
            ),
            historical_points=historical_points,
            required_observations=MIN_OBSERVATIONS_LINEAR,
            available_observations=dataset.observation_count,
        )

    compatibility = check_model_compatibility(
        metadata,
        metric_key=spec.key,
        algorithm=chosen_algorithm,
    )
    if not compatibility['compatible']:
        return _base_unavailable_response(
            status='model_incompatible',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message='Model feature schema is incompatible: ' + ' '.join(compatibility['issues']),
            historical_points=historical_points,
            model_version=metadata.get('version_id'),
            evaluation=metadata.get('evaluation'),
            compatibility=compatibility,
        )

    freshness = check_model_freshness(
        metadata,
        current_observation_count=dataset.observation_count,
        latest_recorded_at=dataset.end_recorded_at,
    )

    t0_raw = metadata.get('t0_iso')
    if not isinstance(t0_raw, str):
        return _base_unavailable_response(
            status='model_incompatible',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message='Model metadata is missing its chronological reference timestamp (t0_iso).',
            historical_points=historical_points,
            model_version=metadata.get('version_id'),
            freshness=freshness,
            compatibility=compatibility,
        )
    try:
        t0_ts = datetime.fromisoformat(t0_raw)
    except ValueError:
        return _base_unavailable_response(
            status='model_incompatible',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message='Model chronological reference timestamp is malformed.',
            historical_points=historical_points,
            model_version=metadata.get('version_id'),
            freshness=freshness,
            compatibility=compatibility,
        )

    expected_features = metadata.get('feature_names')
    if expected_features is not None and list(expected_features) != list(CAUSAL_FEATURE_NAMES):
        return _base_unavailable_response(
            status='model_incompatible',
            spec=spec,
            algorithm=chosen_algorithm,
            horizon=horizon,
            message='Model feature schema does not match the current prediction pipeline.',
            historical_points=historical_points,
            model_version=metadata.get('version_id'),
            freshness=freshness,
            compatibility=compatibility,
        )

    last_ts = dataset.dataframe['recorded_at'].iloc[-1].to_pydatetime()
    recent_values = [float(v) for v in dataset.dataframe['value'].iloc[-3:].tolist()]

    evaluation = metadata.get('evaluation') or {}
    residual_std = evaluation.get('residual_std')
    uncertainty_available = bool(
        evaluation.get('uncertainty_justified')
        and residual_std is not None
        and float(residual_std) > 0.0
    )

    predicted_points: list[dict[str, Any]] = []
    prev_ts = last_ts
    for step in range(1, horizon + 1):
        target_ts = last_ts + timedelta(days=step)
        feature_row = build_single_step_feature_row(
            target_ts,
            t0_ts=t0_ts,
            prev_ts=prev_ts,
            recent_values=recent_values,
        )
        if list(feature_row.columns) != list(CAUSAL_FEATURE_NAMES):
            return _base_unavailable_response(
                status='model_incompatible',
                spec=spec,
                algorithm=chosen_algorithm,
                horizon=horizon,
                message='Generated prediction features do not match model schema.',
                historical_points=historical_points,
                model_version=metadata.get('version_id'),
                freshness=freshness,
                compatibility=compatibility,
            )
        try:
            raw_pred = float(estimator.predict(feature_row)[0])
        except Exception:
            return _base_unavailable_response(
                status='prediction_failed',
                spec=spec,
                algorithm=chosen_algorithm,
                horizon=horizon,
                message='Model failed to produce a prediction for the requested horizon.',
                historical_points=historical_points,
                model_version=metadata.get('version_id'),
                evaluation=evaluation,
                freshness=freshness,
                compatibility=compatibility,
            )

        if not math.isfinite(raw_pred):
            return _base_unavailable_response(
                status='prediction_failed',
                spec=spec,
                algorithm=chosen_algorithm,
                horizon=horizon,
                message='Model produced a non-finite prediction; output suppressed.',
                historical_points=historical_points,
                model_version=metadata.get('version_id'),
                evaluation=evaluation,
                freshness=freshness,
                compatibility=compatibility,
            )

        rounded_pred = round(raw_pred, 2)
        if uncertainty_available:
            half_width = 1.96 * float(residual_std) * math.sqrt(step)
            lower_bound = round(raw_pred - half_width, 2)
            upper_bound = round(raw_pred + half_width, 2)
        else:
            lower_bound = None
            upper_bound = None

        predicted_points.append(
            {
                'step': step,
                'prediction_date': target_ts.date().isoformat(),
                'recorded_at': target_ts.isoformat(),
                'predicted_value': rounded_pred,
                'unit': spec.unit,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'interval_type': 'empirical_residual_interval' if uncertainty_available else None,
                'is_clinical_confidence_interval': False,
                'is_estimate': True,
                'is_experimental_estimate': True,
                'model_version': metadata['version_id'],
            }
        )
        recent_values.append(raw_pred)
        prev_ts = target_ts

    actual_vs_predicted = _compute_actual_vs_predicted(
        dataset.dataframe,
        estimator,
        metadata,
        spec.unit,
    )

    message = (
        f'Generated {horizon}-day experimental estimates using '
        f"{ALGORITHM_LABELS[chosen_algorithm]} (version {metadata['version_id']})."
    )
    if freshness['is_stale']:
        message += ' Note: this model is stale and retraining is recommended.'

    return {
        'status': 'ok',
        'predicted': True,
        'metric_key': spec.key,
        'metric_label': spec.label,
        'unit': spec.unit,
        'algorithm': chosen_algorithm,
        'algorithm_label': ALGORITHM_LABELS[chosen_algorithm],
        'model_version': metadata['version_id'],
        'model_created_at': metadata.get('created_at'),
        'training_observation_count': metadata.get('training_observation_count'),
        'horizon_days': horizon,
        'message': message,
        'historical_points': historical_points,
        'predicted_points': predicted_points,
        'actual_vs_predicted': actual_vs_predicted,
        'evaluation': evaluation,
        'freshness': freshness,
        'compatibility': compatibility,
        'uncertainty_available': uncertainty_available,
        'uncertainty_note': evaluation.get('uncertainty_note'),
        'interval_type': 'empirical_residual_interval' if uncertainty_available else None,
        'is_clinical_confidence_interval': False,
        'interval_disclaimer': INTERVAL_DISCLAIMER,
        'is_experimental_estimate': True,
        'disclaimer': EXPERIMENTAL_PREDICTION_DISCLAIMER,
        'limitations': list(MODEL_LIMITATIONS),
    }
