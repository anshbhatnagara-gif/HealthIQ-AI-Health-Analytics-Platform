import time
from typing import Any

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_engine.storage import TrainingAlreadyInProgressError

from .constants import (
    ALGORITHM_LABELS,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    MAX_TRAINING_DURATION_SECONDS,
    MAX_TRAINING_OBSERVATIONS,
    MODEL_LIMITATIONS,
    RANDOM_FOREST_MAX_DEPTH,
    RANDOM_FOREST_MIN_SAMPLES_LEAF,
    RANDOM_FOREST_N_ESTIMATORS,
    REGRESSION_ALGORITHMS,
    SUPPORTED_ML_METRICS,
)
from .dataset import prepare_metric_dataset, validate_metric_key
from .evaluation import evaluate_regression_predictions
from .features import CAUSAL_FEATURE_NAMES, build_causal_regression_features
from .persistence import (
    acquire_training_lock,
    generate_model_version_id,
    record_failed_training,
    release_training_lock,
    save_model_artifact,
)
from .splitting import chronological_train_test_split


def _build_regression_pipeline(algorithm: str) -> Pipeline:
    if algorithm == ALGORITHM_LINEAR_REGRESSION:
        return Pipeline(
            [
                ('scaler', StandardScaler()),
                ('regressor', LinearRegression()),
            ]
        )
    if algorithm == ALGORITHM_RANDOM_FOREST:
        return Pipeline(
            [
                ('scaler', StandardScaler()),
                (
                    'regressor',
                    RandomForestRegressor(
                        n_estimators=RANDOM_FOREST_N_ESTIMATORS,
                        max_depth=RANDOM_FOREST_MAX_DEPTH,
                        min_samples_leaf=RANDOM_FOREST_MIN_SAMPLES_LEAF,
                        n_jobs=1,
                        random_state=42,
                    ),
                ),
            ]
        )
    raise ValidationError(f'Unsupported regression algorithm "{algorithm}".')


def train_regression_model(
    user: AbstractBaseUser,
    metric_key: str,
    *,
    algorithm: str = ALGORITHM_LINEAR_REGRESSION,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train and chronologically evaluate a user-scoped regression model safely."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to train ML models.')

    spec = validate_metric_key(metric_key)
    if algorithm not in REGRESSION_ALGORITHMS:
        raise ValidationError(
            f'Unsupported regression algorithm "{algorithm}". '
            f'Choose from: {", ".join(REGRESSION_ALGORITHMS)}.'
        )

    dataset = prepare_metric_dataset(user, metric_key, dataframe=dataframe)
    sufficiency = dataset.sufficiency[algorithm]
    if not sufficiency['sufficient']:
        return {
            'status': 'insufficient_data',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': algorithm,
            'algorithm_label': ALGORITHM_LABELS[algorithm],
            'message': sufficiency['reason'],
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }

    try:
        lock_path, lock_token, recovered_stale = acquire_training_lock(
            user,
            spec.key,
            algorithm,
        )
    except TrainingAlreadyInProgressError as error:
        return {
            'status': 'training_in_progress',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': algorithm,
            'algorithm_label': ALGORITHM_LABELS[algorithm],
            'message': str(error),
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }

    started_monotonic = time.monotonic()
    try:
        # Resource limit: keep at most the newest MAX_TRAINING_OBSERVATIONS observations.
        train_source_df = dataset.dataframe
        resource_capped = False
        if len(train_source_df) > MAX_TRAINING_OBSERVATIONS:
            train_source_df = train_source_df.iloc[-MAX_TRAINING_OBSERVATIONS:].reset_index(drop=True)
            resource_capped = True

        X, y, timestamps, t0_iso = build_causal_regression_features(train_source_df)
        split = chronological_train_test_split(X, y, timestamps)

        pipeline = _build_regression_pipeline(algorithm)
        # Fit strictly on chronological training split; test rows never touch scaler or model.
        pipeline.fit(split.X_train, split.y_train.to_numpy(dtype=float))

        elapsed = time.monotonic() - started_monotonic
        if elapsed > MAX_TRAINING_DURATION_SECONDS:
            record_failed_training(
                user,
                metric_key=spec.key,
                algorithm=algorithm,
                status='training_failed',
                reason=f'Training exceeded local time budget ({MAX_TRAINING_DURATION_SECONDS:.0f}s).',
            )
            return {
                'status': 'training_failed',
                'trained': False,
                'metric_key': spec.key,
                'metric_label': spec.label,
                'unit': spec.unit,
                'algorithm': algorithm,
                'algorithm_label': ALGORITHM_LABELS[algorithm],
                'message': (
                    'Local training exceeded the safety time limit and was stopped; '
                    'any previous verified model remains active.'
                ),
                'required_observations': sufficiency['required'],
                'available_observations': sufficiency['available'],
                'metadata': None,
            }

        y_test_pred = pipeline.predict(split.X_test)
        if not np.all(np.isfinite(y_test_pred)):
            record_failed_training(
                user,
                metric_key=spec.key,
                algorithm=algorithm,
                status='training_failed',
                reason='Model produced non-finite holdout predictions and was rejected.',
            )
            return {
                'status': 'training_failed',
                'trained': False,
                'metric_key': spec.key,
                'metric_label': spec.label,
                'unit': spec.unit,
                'algorithm': algorithm,
                'algorithm_label': ALGORITHM_LABELS[algorithm],
                'message': (
                    'Model produced non-finite test predictions and was rejected; '
                    'any previous verified model remains active.'
                ),
                'required_observations': sufficiency['required'],
                'available_observations': sufficiency['available'],
                'metadata': None,
            }

        version_id = generate_model_version_id()
        evaluation = evaluate_regression_predictions(
            split.y_test.to_numpy(dtype=float),
            y_test_pred,
            y_train=split.y_train.to_numpy(dtype=float),
            lag_1_test=split.X_test['lag_1'].to_numpy(dtype=float),
            model_version=version_id,
            metric_unit=spec.unit,
        )

        # Store only minimal aggregate metadata; never persist raw health observations or PII.
        metadata_payload = {
            'feature_names': list(CAUSAL_FEATURE_NAMES),
            't0_iso': t0_iso,
            'train_cutoff_at': split.train_cutoff_at,
            'training_observation_count': len(train_source_df),
            'raw_record_count': dataset.raw_record_count,
            'invalid_dropped_count': dataset.invalid_dropped_count,
            'duplicate_timestamp_count': dataset.duplicate_timestamp_count,
            'resource_capped': resource_capped,
            'training_duration_seconds': round(time.monotonic() - started_monotonic, 4),
            'train_date_range': {
                'start': split.train_timestamps.iloc[0].isoformat(),
                'end': split.train_timestamps.iloc[-1].isoformat(),
            },
            'test_date_range': {
                'start': split.test_timestamps.iloc[0].isoformat(),
                'end': split.test_timestamps.iloc[-1].isoformat(),
            },
            'evaluation': evaluation,
            'limitations': list(MODEL_LIMITATIONS),
        }

        saved_metadata = save_model_artifact(
            user,
            metric_key=spec.key,
            algorithm=algorithm,
            estimator=pipeline,
            metadata=metadata_payload,
            version_id=version_id,
        )

        message = (
            f"{ALGORITHM_LABELS[algorithm]} trained on {evaluation['train_sample_count']} "
            f"observations and evaluated on {evaluation['test_sample_count']} held-out "
            f"observations (MAE: {evaluation['mae']} {spec.unit})."
        )
        if resource_capped:
            message += f' Input was capped to the most recent {MAX_TRAINING_OBSERVATIONS} observations.'
        if recovered_stale:
            message += ' Recovered from a previously interrupted training lock.'

        return {
            'status': 'trained',
            'trained': True,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': algorithm,
            'algorithm_label': ALGORITHM_LABELS[algorithm],
            'version_id': saved_metadata['version_id'],
            'resource_capped': resource_capped,
            'recovered_stale_lock': recovered_stale,
            'message': message,
            'evaluation': evaluation,
            'metadata': saved_metadata,
        }
    except KeyboardInterrupt:
        record_failed_training(
            user,
            metric_key=spec.key,
            algorithm=algorithm,
            status='interrupted',
            reason='Training was interrupted; previous verified model remains active.',
        )
        raise
    except Exception:
        record_failed_training(
            user,
            metric_key=spec.key,
            algorithm=algorithm,
            status='training_failed',
            reason='Unexpected local training error; previous verified model remains active.',
        )
        return {
            'status': 'training_failed',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': algorithm,
            'algorithm_label': ALGORITHM_LABELS[algorithm],
            'message': (
                'Model training failed safely. Any previously verified model remains active.'
            ),
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }
    finally:
        release_training_lock(lock_path, lock_token)


def train_all_eligible_models(
    user: AbstractBaseUser,
    *,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train all eligible regression and anomaly models for an authenticated user."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to train ML models.')

    from .anomaly import train_anomaly_model

    results: list[dict[str, Any]] = []
    trained_count = 0
    skipped_count = 0
    failed_count = 0
    in_progress_count = 0

    for metric_key in SUPPORTED_ML_METRICS:
        for algorithm in REGRESSION_ALGORITHMS:
            outcome = train_regression_model(
                user,
                metric_key,
                algorithm=algorithm,
                dataframe=dataframe,
            )
            results.append(outcome)
            if outcome['trained']:
                trained_count += 1
            elif outcome['status'] == 'training_in_progress':
                in_progress_count += 1
            elif outcome['status'] == 'training_failed':
                failed_count += 1
            else:
                skipped_count += 1

        anomaly_outcome = train_anomaly_model(
            user,
            metric_key,
            dataframe=dataframe,
        )
        results.append(anomaly_outcome)
        if anomaly_outcome['trained']:
            trained_count += 1
        elif anomaly_outcome['status'] == 'training_in_progress':
            in_progress_count += 1
        elif anomaly_outcome['status'] == 'training_failed':
            failed_count += 1
        else:
            skipped_count += 1

    return {
        'trained_count': trained_count,
        'skipped_count': skipped_count,
        'failed_count': failed_count,
        'in_progress_count': in_progress_count,
        'results': results,
    }
