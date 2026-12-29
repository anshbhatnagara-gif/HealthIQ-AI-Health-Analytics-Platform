import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied
from django.utils import timezone
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ml_engine.storage import (
    PrivateModelStorage,
    TrainingAlreadyInProgressError,
    UnsafeModelStoragePath,
    assert_safe_regular_file,
    owner_storage_directory,
    resolve_model_storage_path,
    storage_file_lock,
)

from .constants import (
    ALGORITHM_ISOLATION_FOREST,
    ALGORITHM_LABELS,
    ANOMALY_DETECTION_DISCLAIMER,
    MAX_ANOMALY_HISTORY_BYTES,
    MAX_ANOMALY_HISTORY_ENTRIES,
    MAX_TRAINING_DURATION_SECONDS,
    MAX_TRAINING_OBSERVATIONS,
    MIN_OBSERVATIONS_ANOMALY,
    REGISTRY_LOCK_TIMEOUT_SECONDS,
)
from .dataset import prepare_metric_dataset, validate_metric_key
from .features import ANOMALY_FEATURE_NAMES, build_anomaly_features
from .persistence import (
    UnsafeModelArtifactError,
    _write_json_file,
    acquire_training_lock,
    check_model_freshness,
    generate_model_version_id,
    load_model_artifact,
    record_failed_training,
    release_training_lock,
    save_model_artifact,
)


def _build_anomaly_pipeline() -> Pipeline:
    return Pipeline(
        [
            ('scaler', RobustScaler()),
            (
                'detector',
                IsolationForest(
                    contamination='auto',
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _anomaly_history_rel_path(user: AbstractBaseUser, metric_slug: str) -> str:
    return f'{owner_storage_directory(user.pk)}/{metric_slug}/anomaly_history.json'


def _anomaly_history_lock_rel_path(user: AbstractBaseUser, metric_slug: str) -> str:
    return f'{owner_storage_directory(user.pk)}/{metric_slug}/.anomaly_history.lock'


def get_anomaly_history(
    user: AbstractBaseUser,
    metric_key: str,
) -> list[dict[str, Any]]:
    """Read owner-scoped, minimum-information anomaly history safely."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to view anomaly history.')

    spec = validate_metric_key(metric_key)
    storage = PrivateModelStorage()
    history_path = resolve_model_storage_path(
        storage,
        _anomaly_history_rel_path(user, spec.slug),
    )
    if not history_path.exists():
        return []
    try:
        assert_safe_regular_file(history_path, max_bytes=MAX_ANOMALY_HISTORY_BYTES)
        payload = json.loads(history_path.read_text(encoding='utf-8'))
    except (UnsafeModelStoragePath, OSError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get('entries'), list):
        return []
    expected_owner = owner_storage_directory(user.pk)
    if payload.get('owner_hash') != expected_owner or payload.get('metric_key') != spec.key:
        return []
    return payload['entries'][:MAX_ANOMALY_HISTORY_ENTRIES]


def _persist_anomaly_history(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    metric_slug: str,
    model_version: str,
    flagged: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist only minimum statistical fields per flagged outlier, owner-scoped and locked."""
    if not flagged:
        return get_anomaly_history(user, metric_key)

    storage = PrivateModelStorage()
    owner_hash = owner_storage_directory(user.pk)
    history_rel = _anomaly_history_rel_path(user, metric_slug)
    lock_rel = _anomaly_history_lock_rel_path(user, metric_slug)
    detected_at = timezone.now().isoformat()

    with storage_file_lock(
        storage,
        lock_rel,
        timeout_seconds=REGISTRY_LOCK_TIMEOUT_SECONDS,
    ):
        history_path = resolve_model_storage_path(storage, history_rel)
        existing_entries: list[dict[str, Any]] = []
        if history_path.exists():
            try:
                assert_safe_regular_file(history_path, max_bytes=MAX_ANOMALY_HISTORY_BYTES)
                data = json.loads(history_path.read_text(encoding='utf-8'))
                if (
                    isinstance(data, dict)
                    and data.get('owner_hash') == owner_hash
                    and data.get('metric_key') == metric_key
                    and isinstance(data.get('entries'), list)
                ):
                    existing_entries = [
                        item for item in data['entries'] if isinstance(item, dict)
                    ]
            except (UnsafeModelStoragePath, OSError, ValueError, json.JSONDecodeError):
                existing_entries = []

        seen_keys = {
            (entry.get('recorded_at'), entry.get('model_version'))
            for entry in existing_entries
        }
        new_entries: list[dict[str, Any]] = []
        for item in flagged:
            dedup_key = (item.get('recorded_at'), model_version)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            # Minimum information only: no notes, email, full name, or full health series.
            new_entries.append(
                {
                    'recorded_at': item['recorded_at'],
                    'value': item['value'],
                    'unit': item['unit'],
                    'anomaly_score': item['anomaly_score'],
                    'median_baseline': item['median_baseline'],
                    'iqr_baseline': item.get('iqr_baseline'),
                    'deviation_from_median': item['deviation_from_median'],
                    'robust_z_score': item.get('robust_z_score'),
                    'model_version': model_version,
                    'detected_at': detected_at,
                    'label': 'Statistical outlier',
                }
            )

        merged = (new_entries + existing_entries)[:MAX_ANOMALY_HISTORY_ENTRIES]
        if new_entries:
            _write_json_file(
                history_path,
                {
                    'owner_hash': owner_hash,
                    'metric_key': metric_key,
                    'updated_at': detected_at,
                    'entries': merged,
                },
            )
        return merged


def train_anomaly_model(
    user: AbstractBaseUser,
    metric_key: str,
    *,
    dataframe: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fit and persist an owner-isolated Isolation Forest model safely."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to train anomaly detection models.')

    spec = validate_metric_key(metric_key)
    dataset = prepare_metric_dataset(user, metric_key, dataframe=dataframe)
    sufficiency = dataset.sufficiency[ALGORITHM_ISOLATION_FOREST]

    if not sufficiency['sufficient']:
        return {
            'status': 'insufficient_data',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': ALGORITHM_ISOLATION_FOREST,
            'algorithm_label': ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST],
            'message': sufficiency['reason'],
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }

    values = dataset.dataframe['value'].to_numpy(dtype=float)
    if float(np.std(values)) <= 1e-9:
        return {
            'status': 'insufficient_variance',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': ALGORITHM_ISOLATION_FOREST,
            'algorithm_label': ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST],
            'message': (
                f'Cannot train outlier detector for {spec.label}: all recorded values '
                'are identical (zero variance).'
            ),
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }

    try:
        lock_path, lock_token, recovered_stale = acquire_training_lock(
            user,
            spec.key,
            ALGORITHM_ISOLATION_FOREST,
        )
    except TrainingAlreadyInProgressError as error:
        return {
            'status': 'training_in_progress',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': ALGORITHM_ISOLATION_FOREST,
            'algorithm_label': ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST],
            'message': str(error),
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }

    started_monotonic = time.monotonic()
    try:
        train_df = dataset.dataframe
        resource_capped = False
        if len(train_df) > MAX_TRAINING_OBSERVATIONS:
            train_df = train_df.iloc[-MAX_TRAINING_OBSERVATIONS:].reset_index(drop=True)
            resource_capped = True

        X_anom = build_anomaly_features(train_df)
        pipeline = _build_anomaly_pipeline()
        pipeline.fit(X_anom)

        elapsed = time.monotonic() - started_monotonic
        if elapsed > MAX_TRAINING_DURATION_SECONDS:
            record_failed_training(
                user,
                metric_key=spec.key,
                algorithm=ALGORITHM_ISOLATION_FOREST,
                status='training_failed',
                reason=f'Anomaly training exceeded local time budget ({MAX_TRAINING_DURATION_SECONDS:.0f}s).',
            )
            return {
                'status': 'training_failed',
                'trained': False,
                'metric_key': spec.key,
                'metric_label': spec.label,
                'unit': spec.unit,
                'algorithm': ALGORITHM_ISOLATION_FOREST,
                'algorithm_label': ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST],
                'message': (
                    'Anomaly detector training exceeded the local time limit; '
                    'any previous verified model remains active.'
                ),
                'required_observations': sufficiency['required'],
                'available_observations': sufficiency['available'],
                'metadata': None,
            }

        version_id = generate_model_version_id()
        saved_metadata = save_model_artifact(
            user,
            metric_key=spec.key,
            algorithm=ALGORITHM_ISOLATION_FOREST,
            estimator=pipeline,
            metadata={
                'feature_names': list(ANOMALY_FEATURE_NAMES),
                'training_observation_count': len(train_df),
                'raw_record_count': dataset.raw_record_count,
                'resource_capped': resource_capped,
                'training_duration_seconds': round(elapsed, 4),
                'evaluation': {
                    'model_version': version_id,
                    'evaluated_at': timezone.now().isoformat(),
                    'readiness_status': 'experimental_unsupervised',
                    'readiness_label': 'Experimental — unsupervised statistical outlier detector',
                    'is_production_ready': False,
                    'is_medically_validated': False,
                },
                'limitations': [
                    'Flags statistical deviations from your own logged history only.',
                    'Unusual observations are not automatically medical problems, diagnoses, or emergencies.',
                ],
            },
            version_id=version_id,
        )

        return {
            'status': 'trained',
            'trained': True,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': ALGORITHM_ISOLATION_FOREST,
            'algorithm_label': ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST],
            'version_id': saved_metadata['version_id'],
            'resource_capped': resource_capped,
            'recovered_stale_lock': recovered_stale,
            'message': (
                f"Isolation Forest outlier detector trained on {len(train_df)} "
                f"{spec.label} observations."
            ),
            'metadata': saved_metadata,
        }
    except KeyboardInterrupt:
        record_failed_training(
            user,
            metric_key=spec.key,
            algorithm=ALGORITHM_ISOLATION_FOREST,
            status='interrupted',
            reason='Anomaly training was interrupted; previous verified model remains active.',
        )
        raise
    except Exception:
        record_failed_training(
            user,
            metric_key=spec.key,
            algorithm=ALGORITHM_ISOLATION_FOREST,
            status='training_failed',
            reason='Unexpected local anomaly training error; previous verified model remains active.',
        )
        return {
            'status': 'training_failed',
            'trained': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': ALGORITHM_ISOLATION_FOREST,
            'algorithm_label': ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST],
            'message': (
                'Anomaly detector training failed safely. Any previously verified model remains active.'
            ),
            'required_observations': sufficiency['required'],
            'available_observations': sufficiency['available'],
            'metadata': None,
        }
    finally:
        release_training_lock(lock_path, lock_token)


def detect_metric_anomalies(
    user: AbstractBaseUser,
    metric_key: str,
    *,
    dataframe: pd.DataFrame | None = None,
    fit_if_missing: bool = True,
    persist_history: bool = True,
) -> dict[str, Any]:
    """Identify explainable statistical outliers and maintain minimal owner-scoped history."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required for anomaly detection.')

    spec = validate_metric_key(metric_key)
    dataset = prepare_metric_dataset(user, metric_key, dataframe=dataframe)
    sufficiency = dataset.sufficiency[ALGORITHM_ISOLATION_FOREST]
    existing_history = get_anomaly_history(user, spec.key)

    if not sufficiency['sufficient']:
        return {
            'status': 'insufficient_data',
            'available': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'observation_count': dataset.observation_count,
            'required_observations': MIN_OBSERVATIONS_ANOMALY,
            'missing_observations': sufficiency['missing'],
            'model_version': None,
            'freshness': None,
            'anomaly_count': 0,
            'observations': [],
            'history': existing_history,
            'history_count': len(existing_history),
            'message': sufficiency['reason'],
            'disclaimer': ANOMALY_DETECTION_DISCLAIMER,
        }

    values = dataset.dataframe['value'].to_numpy(dtype=float)
    if float(np.std(values)) <= 1e-9:
        return {
            'status': 'insufficient_variance',
            'available': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'observation_count': dataset.observation_count,
            'required_observations': MIN_OBSERVATIONS_ANOMALY,
            'missing_observations': 0,
            'model_version': None,
            'freshness': None,
            'anomaly_count': 0,
            'observations': [],
            'history': existing_history,
            'history_count': len(existing_history),
            'message': f'All {dataset.observation_count} observations share the same value; no statistical outliers exist.',
            'disclaimer': ANOMALY_DETECTION_DISCLAIMER,
        }

    X_anom = build_anomaly_features(dataset.dataframe)
    model_version = None
    freshness = None
    pipeline: Pipeline | None = None
    try:
        pipeline, metadata = load_model_artifact(
            user,
            metric_key=spec.key,
            algorithm=ALGORITHM_ISOLATION_FOREST,
        )
        model_version = metadata['version_id']
        freshness = check_model_freshness(
            metadata,
            current_observation_count=dataset.observation_count,
            latest_recorded_at=dataset.end_recorded_at,
        )
    except FileNotFoundError:
        if not fit_if_missing:
            return {
                'status': 'model_not_trained',
                'available': False,
                'metric_key': spec.key,
                'metric_label': spec.label,
                'unit': spec.unit,
                'observation_count': dataset.observation_count,
                'required_observations': MIN_OBSERVATIONS_ANOMALY,
                'missing_observations': 0,
                'model_version': None,
                'freshness': None,
                'anomaly_count': 0,
                'observations': [],
                'history': existing_history,
                'history_count': len(existing_history),
                'message': f'Train the Isolation Forest detector for {spec.label} first.',
                'disclaimer': ANOMALY_DETECTION_DISCLAIMER,
            }
        pipeline = _build_anomaly_pipeline()
        pipeline.fit(X_anom)
        model_version = 'session-fitted'
    except (UnsafeModelArtifactError, UnsafeModelStoragePath) as error:
        return {
            'status': 'artifact_rejected',
            'available': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'observation_count': dataset.observation_count,
            'required_observations': MIN_OBSERVATIONS_ANOMALY,
            'missing_observations': 0,
            'model_version': None,
            'freshness': None,
            'anomaly_count': 0,
            'observations': [],
            'history': existing_history,
            'history_count': len(existing_history),
            'message': f'Saved outlier model failed security validation: {error}',
            'disclaimer': ANOMALY_DETECTION_DISCLAIMER,
        }
    except Exception:
        return {
            'status': 'model_load_failed',
            'available': False,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'observation_count': dataset.observation_count,
            'required_observations': MIN_OBSERVATIONS_ANOMALY,
            'missing_observations': 0,
            'model_version': None,
            'freshness': None,
            'anomaly_count': 0,
            'observations': [],
            'history': existing_history,
            'history_count': len(existing_history),
            'message': 'Saved outlier model could not be loaded safely. Retrain to restore detection.',
            'disclaimer': ANOMALY_DETECTION_DISCLAIMER,
        }

    labels = pipeline.predict(X_anom)
    scores = pipeline.decision_function(X_anom)

    median_val = float(np.median(values))
    mad = float(np.median(np.abs(values - median_val)))
    q25, q75 = np.percentile(values, [25, 75])
    iqr = float(q75 - q25)
    scale = mad * 1.4826 if mad > 1e-9 else (iqr / 1.349 if iqr > 1e-9 else float(np.std(values)))

    flagged: list[dict[str, Any]] = []
    for idx, row in enumerate(dataset.dataframe.itertuples(index=False)):
        if int(labels[idx]) != -1:
            continue
        val = float(row.value)
        deviation = val - median_val
        robust_z = (deviation / scale) if scale > 1e-9 else 0.0
        direction = 'above' if deviation >= 0 else 'below'
        abs_dev = abs(deviation)

        if abs(robust_z) >= 2.0:
            pattern_note = (
                f'Statistical deviation: {val:.2f} {spec.unit} is {abs_dev:.2f} {spec.unit} {direction} '
                f'your historical median ({median_val:.2f} {spec.unit}; IQR {iqr:.2f} {spec.unit}; '
                f'robust z-score {robust_z:.2f}). This reflects a pattern difference only and does not '
                'indicate a medical condition.'
            )
        else:
            pattern_note = (
                f'Statistical deviation: {val:.2f} {spec.unit} logged at {row.recorded_at.strftime("%H:%M UTC")} '
                f'showed an unusual value/time-of-day combination relative to your historical median '
                f'({median_val:.2f} {spec.unit}; IQR {iqr:.2f} {spec.unit}). '
                'This does not necessarily represent a health concern.'
            )

        flagged.append(
            {
                'recorded_at': row.recorded_at.isoformat(),
                'value': round(val, 2),
                'unit': spec.unit,
                'anomaly_score': round(float(scores[idx]), 4),
                'median_baseline': round(median_val, 2),
                'iqr_baseline': round(iqr, 2),
                'deviation_from_median': round(deviation, 2),
                'robust_z_score': round(robust_z, 2) if math.isfinite(robust_z) else None,
                'model_version': model_version,
                'label': 'Statistical outlier',
                'explanation': pattern_note,
            }
        )

    flagged.sort(key=lambda item: item['anomaly_score'])

    history = existing_history
    if persist_history and model_version and model_version != 'session-fitted' and flagged:
        history = _persist_anomaly_history(
            user,
            metric_key=spec.key,
            metric_slug=spec.slug,
            model_version=model_version,
            flagged=flagged,
        )

    return {
        'status': 'ok',
        'available': True,
        'metric_key': spec.key,
        'metric_label': spec.label,
        'unit': spec.unit,
        'observation_count': dataset.observation_count,
        'required_observations': MIN_OBSERVATIONS_ANOMALY,
        'missing_observations': 0,
        'model_version': model_version,
        'freshness': freshness,
        'median_baseline': round(median_val, 2),
        'iqr': round(iqr, 2),
        'anomaly_count': len(flagged),
        'observations': flagged,
        'history': history,
        'history_count': len(history),
        'message': (
            f'Detected {len(flagged)} statistical outlier(s) across '
            f'{dataset.observation_count} observations.'
        ),
        'disclaimer': ANOMALY_DETECTION_DISCLAIMER,
    }
