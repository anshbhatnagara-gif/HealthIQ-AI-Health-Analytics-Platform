from datetime import datetime, timezone as dt_timezone
import hashlib
import hmac
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import joblib
import sklearn
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied, ValidationError
from django.utils import timezone
from django.utils.crypto import salted_hmac
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml_engine.storage import (
    PrivateModelStorage,
    TrainingAlreadyInProgressError,
    UnsafeModelStoragePath,
    assert_safe_regular_file,
    is_exclusive_lock_active,
    owner_storage_directory,
    release_exclusive_lock,
    resolve_model_storage_path,
    storage_file_lock,
    try_acquire_exclusive_lock,
)

from .constants import (
    ALGORITHM_ISOLATION_FOREST,
    ALGORITHM_LABELS,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    FEATURE_SCHEMA_VERSION,
    MAX_FAILED_TRAINING_RECORDS,
    MAX_METADATA_BYTES,
    MAX_MODEL_ARTIFACT_BYTES,
    MAX_REGISTRY_BYTES,
    MAX_VERSIONS_PER_METRIC_ALGORITHM,
    MODEL_STALE_AFTER_DAYS,
    MODEL_STALE_NEW_OBSERVATIONS_THRESHOLD,
    MODEL_STATUS_ACTIVE,
    MODEL_STATUS_FAILED,
    MODEL_STATUS_RETIRED,
    MODEL_STATUS_VERIFIED,
    REGISTRY_LOCK_TIMEOUT_SECONDS,
    REGISTRY_SCHEMA_VERSION,
    SUPPORTED_ML_METRICS,
    TRAINING_LOCK_STALE_SECONDS,
)
from .dataset import validate_metric_key
from .features import ANOMALY_FEATURE_NAMES, CAUSAL_FEATURE_NAMES

_VERSION_ID_RE = re.compile(r'^[A-Za-z0-9_-]{8,64}$')
_SHA256_RE = re.compile(r'^[a-f0-9]{64}$')

_EXPECTED_FINAL_ESTIMATOR = {
    ALGORITHM_LINEAR_REGRESSION: LinearRegression,
    ALGORITHM_RANDOM_FOREST: RandomForestRegressor,
    ALGORITHM_ISOLATION_FOREST: IsolationForest,
}

_EXPECTED_FEATURE_NAMES = {
    ALGORITHM_LINEAR_REGRESSION: list(CAUSAL_FEATURE_NAMES),
    ALGORITHM_RANDOM_FOREST: list(CAUSAL_FEATURE_NAMES),
    ALGORITHM_ISOLATION_FOREST: list(ANOMALY_FEATURE_NAMES),
}

_REQUIRED_METADATA_KEYS = frozenset({
    'version_id',
    'owner_hash',
    'metric_key',
    'unit',
    'algorithm',
    'estimator_class',
    'feature_schema_version',
    'created_at',
    'artifact_filename',
    'artifact_sha256',
    'artifact_hmac',
})

# Keys that must never appear inside persisted ML model metadata artifacts.
_FORBIDDEN_METADATA_KEYS = frozenset({
    'raw_records',
    'health_records',
    'training_rows',
    'training_data',
    'dataframe',
    'notes',
    'email',
    'full_name',
    'password',
    'values',
    'observations',
})


class UnsafeModelArtifactError(ValueError):
    """Raised when a model artifact fails integrity, ownership, or safety checks."""


class ModelLifecycleError(ValueError):
    """Raised when a requested model lifecycle transition is invalid or unsafe."""


def _sanitize_text(text: str, *, max_length: int = 240) -> str:
    cleaned = ' '.join(str(text or '').split())
    return cleaned[:max_length]


def _canonical_metadata_bytes(metadata_without_hmac: dict[str, Any]) -> bytes:
    return json.dumps(
        metadata_without_hmac,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')


def _compute_artifact_hmac(artifact_bytes: bytes, metadata_without_hmac: dict[str, Any]) -> str:
    payload = artifact_bytes + b'|' + _canonical_metadata_bytes(metadata_without_hmac)
    return salted_hmac(
        'healthiq.ml.artifact.v1',
        payload,
        algorithm='sha256',
    ).hexdigest()


def _require_authenticated_user(user: AbstractBaseUser) -> None:
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to access private ML models.')


def _validate_algorithm(algorithm: str) -> str:
    if algorithm not in _EXPECTED_FINAL_ESTIMATOR:
        raise ValidationError(f'Unsupported ML algorithm "{algorithm}".')
    return algorithm


def _validate_version_id(version_id: str) -> str:
    if not isinstance(version_id, str) or not _VERSION_ID_RE.fullmatch(version_id):
        raise UnsafeModelArtifactError('Invalid model version identifier.')
    return version_id


def generate_model_version_id() -> str:
    return f"{timezone.now().strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def _registry_relative_path(user: AbstractBaseUser, metric_slug: str) -> str:
    return f'{owner_storage_directory(user.pk)}/{metric_slug}/registry.json'


def _registry_lock_relative_path(user: AbstractBaseUser, metric_slug: str) -> str:
    return f'{owner_storage_directory(user.pk)}/{metric_slug}/.registry.lock'


def _training_lock_relative_path(
    user: AbstractBaseUser,
    metric_slug: str,
    algorithm: str,
) -> str:
    return f'{owner_storage_directory(user.pk)}/{metric_slug}/.training_{algorithm}.lock'


def _read_registry_unlocked(storage: PrivateModelStorage, rel_path: str) -> dict[str, Any]:
    path = resolve_model_storage_path(storage, rel_path)
    if not path.exists():
        return {'schema_version': REGISTRY_SCHEMA_VERSION, 'algorithms': {}}
    assert_safe_regular_file(path, max_bytes=MAX_REGISTRY_BYTES)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, json.JSONDecodeError):
        return {'schema_version': REGISTRY_SCHEMA_VERSION, 'algorithms': {}}
    if not isinstance(data, dict) or not isinstance(data.get('algorithms'), dict):
        return {'schema_version': REGISTRY_SCHEMA_VERSION, 'algorithms': {}}
    data.setdefault('schema_version', '1.0')
    return data


def _normalize_algo_entry(algo_entry: Any) -> dict[str, Any]:
    if not isinstance(algo_entry, dict):
        return {'active_version': None, 'versions': [], 'failed_attempts': []}
    active = algo_entry.get('active_version')
    raw_versions = algo_entry.get('versions')
    versions: list[dict[str, Any]] = []
    if isinstance(raw_versions, list):
        for entry in raw_versions:
            if not isinstance(entry, dict):
                continue
            vid = entry.get('version_id')
            if not isinstance(vid, str) or not _VERSION_ID_RE.fullmatch(vid):
                continue
            item = dict(entry)
            if not item.get('lifecycle_status'):
                item['lifecycle_status'] = (
                    MODEL_STATUS_ACTIVE if vid == active else MODEL_STATUS_VERIFIED
                )
            item.setdefault('verified', True)
            item.setdefault('retired_at', None)
            item.setdefault('retirement_reason', None)
            item.setdefault('replaced_by', None)
            item.setdefault('rollback_from', None)
            versions.append(item)

    raw_failed = algo_entry.get('failed_attempts')
    failed_attempts: list[dict[str, Any]] = []
    if isinstance(raw_failed, list):
        for entry in raw_failed:
            if isinstance(entry, dict) and entry.get('failed_at'):
                failed_attempts.append(dict(entry))

    return {
        'active_version': active if isinstance(active, str) and _VERSION_ID_RE.fullmatch(active) else None,
        'versions': versions,
        'failed_attempts': failed_attempts[:MAX_FAILED_TRAINING_RECORDS],
    }


def _write_json_file(target_path: Path, payload: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_symlink():
        raise UnsafeModelStoragePath('Symlinks are not allowed as model metadata or registry files.')
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=target_path.parent,
            prefix='tmp_',
            suffix='.json',
            delete=False,
        ) as tmp_file:
            json.dump(payload, tmp_file, indent=2, sort_keys=True)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
            tmp_name = tmp_file.name
        Path(tmp_name).replace(target_path)
    except Exception:
        if tmp_name:
            Path(tmp_name).unlink(missing_ok=True)
        raise


def _cleanup_temp_files_in_dir(directory: Path) -> int:
    """Remove orphaned temporary files left behind by interrupted writes."""
    if not directory.exists() or directory.is_symlink() or not directory.is_dir():
        return 0
    removed = 0
    for child in directory.iterdir():
        if child.is_symlink():
            continue
        if child.is_file() and child.name.startswith('tmp_') and (
            child.name.endswith('.joblib') or child.name.endswith('.json')
        ):
            try:
                child.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def acquire_training_lock(
    user: AbstractBaseUser,
    metric_key: str,
    algorithm: str,
) -> tuple[Path, str, bool]:
    """Acquire an exclusive training lock for one owner, metric, and algorithm."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)
    storage = PrivateModelStorage()
    lock_rel = _training_lock_relative_path(user, spec.slug, algorithm)
    lock_path, token, recovered = try_acquire_exclusive_lock(
        storage,
        lock_rel,
        stale_after_seconds=TRAINING_LOCK_STALE_SECONDS,
        metadata={
            'owner_hash': owner_storage_directory(user.pk)[:16],
            'metric_key': spec.key,
            'algorithm': algorithm,
        },
    )
    if recovered:
        metric_dir = resolve_model_storage_path(
            storage,
            f'{owner_storage_directory(user.pk)}/{spec.slug}',
        )
        _cleanup_temp_files_in_dir(metric_dir)
        record_failed_training(
            user,
            metric_key=spec.key,
            algorithm=algorithm,
            status='interrupted',
            reason='Recovered stale training lock from a previously interrupted run.',
        )
    return lock_path, token, recovered


def release_training_lock(lock_path: Path, token: str) -> None:
    release_exclusive_lock(lock_path, token)


def is_training_in_progress(
    user: AbstractBaseUser,
    metric_key: str,
    algorithm: str,
) -> bool:
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)
    storage = PrivateModelStorage()
    lock_rel = _training_lock_relative_path(user, spec.slug, algorithm)
    try:
        return is_exclusive_lock_active(
            storage,
            lock_rel,
            stale_after_seconds=TRAINING_LOCK_STALE_SECONDS,
        )
    except UnsafeModelStoragePath:
        return False


def validate_model_metadata(
    metadata: Any,
    *,
    expected_owner_hash: str,
    expected_metric_key: str,
    expected_unit: str,
    expected_algorithm: str,
    require_signature: bool = True,
) -> dict[str, Any]:
    """Validate persisted model metadata schema, ownership, and safety invariants."""
    if not isinstance(metadata, dict):
        raise UnsafeModelArtifactError('Invalid model metadata structure.')

    forbidden_found = _FORBIDDEN_METADATA_KEYS.intersection(metadata.keys())
    if forbidden_found:
        raise UnsafeModelArtifactError(
            'Model metadata contains disallowed raw data fields.'
        )

    required_keys = (
        _REQUIRED_METADATA_KEYS
        if require_signature
        else _REQUIRED_METADATA_KEYS - {'artifact_hmac'}
    )
    missing = [key for key in required_keys if key not in metadata]
    if missing:
        raise UnsafeModelArtifactError(
            f'Model metadata is missing required field(s): {", ".join(sorted(missing))}.'
        )

    _validate_version_id(str(metadata.get('version_id', '')))

    if metadata.get('owner_hash') != expected_owner_hash:
        raise UnsafeModelArtifactError('Model artifact ownership check failed.')
    if metadata.get('metric_key') != expected_metric_key:
        raise UnsafeModelArtifactError('Model metadata metric does not match request.')
    if metadata.get('unit') != expected_unit:
        raise UnsafeModelArtifactError('Model metadata unit does not match metric specification.')
    if metadata.get('algorithm') != expected_algorithm:
        raise UnsafeModelArtifactError('Model metadata algorithm does not match request.')

    expected_cls_name = _EXPECTED_FINAL_ESTIMATOR[expected_algorithm].__name__
    if metadata.get('estimator_class') != expected_cls_name:
        raise UnsafeModelArtifactError('Model metadata estimator class does not match algorithm.')

    if metadata.get('artifact_filename') != 'model.joblib':
        raise UnsafeModelArtifactError('Unexpected model artifact filename.')

    sha256_val = metadata.get('artifact_sha256')
    if not isinstance(sha256_val, str) or not _SHA256_RE.fullmatch(sha256_val):
        raise UnsafeModelArtifactError('Model metadata SHA-256 digest is invalid.')

    if require_signature:
        hmac_val = metadata.get('artifact_hmac')
        if not isinstance(hmac_val, str) or not _SHA256_RE.fullmatch(hmac_val):
            raise UnsafeModelArtifactError('Model metadata HMAC signature is invalid.')

    created_at = metadata.get('created_at')
    if not isinstance(created_at, str):
        raise UnsafeModelArtifactError('Model metadata creation timestamp is invalid.')
    try:
        datetime.fromisoformat(created_at)
    except ValueError as error:
        raise UnsafeModelArtifactError('Model metadata creation timestamp is malformed.') from error

    return metadata


def check_model_compatibility(
    metadata: dict[str, Any] | None,
    *,
    metric_key: str,
    algorithm: str,
) -> dict[str, Any]:
    """Check whether a saved model's schema, unit, features, and runtime are compatible."""
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)

    current_sklearn = sklearn.__version__
    expected_features = _EXPECTED_FEATURE_NAMES[algorithm]
    expected_cls = _EXPECTED_FINAL_ESTIMATOR[algorithm].__name__

    if not isinstance(metadata, dict):
        return {
            'compatible': False,
            'issues': ['Model metadata is missing or unreadable.'],
            'warnings': [],
            'schema_version': None,
            'expected_schema_version': FEATURE_SCHEMA_VERSION,
            'unit_match': False,
            'feature_names_match': False,
            'estimator_class_match': False,
            'sklearn_version': None,
            'current_sklearn_version': current_sklearn,
        }

    issues: list[str] = []
    warnings: list[str] = []

    schema_version = metadata.get('feature_schema_version')
    if schema_version != FEATURE_SCHEMA_VERSION:
        issues.append(
            f'Incompatible feature schema version "{schema_version}" '
            f'(expected "{FEATURE_SCHEMA_VERSION}").'
        )

    unit_match = metadata.get('unit') == spec.unit
    if not unit_match:
        issues.append(
            f'Metric unit mismatch: model uses "{metadata.get("unit")}", '
            f'expected "{spec.unit}".'
        )

    saved_features = metadata.get('feature_names')
    if saved_features is None:
        # Backward compatibility for Phase 9 artifacts if feature_names is absent.
        feature_names_match = True
    elif isinstance(saved_features, list) and saved_features == expected_features:
        feature_names_match = True
    else:
        feature_names_match = False
        issues.append('Feature schema names or ordering do not match the current pipeline.')

    estimator_class_match = metadata.get('estimator_class') == expected_cls
    if not estimator_class_match:
        issues.append(
            f'Estimator class mismatch: model uses "{metadata.get("estimator_class")}", '
            f'expected "{expected_cls}".'
        )

    saved_sklearn = metadata.get('sklearn_version')
    if isinstance(saved_sklearn, str) and saved_sklearn != current_sklearn:
        saved_major = saved_sklearn.split('.')[0]
        curr_major = current_sklearn.split('.')[0]
        if saved_major != curr_major:
            issues.append(
                f'Incompatible scikit-learn major version ({saved_sklearn} vs {current_sklearn}).'
            )
        else:
            warnings.append(
                f'Trained with scikit-learn {saved_sklearn}; current runtime is {current_sklearn}.'
            )

    return {
        'compatible': len(issues) == 0,
        'issues': issues,
        'warnings': warnings,
        'schema_version': schema_version,
        'expected_schema_version': FEATURE_SCHEMA_VERSION,
        'unit_match': unit_match,
        'feature_names_match': feature_names_match,
        'estimator_class_match': estimator_class_match,
        'sklearn_version': saved_sklearn,
        'current_sklearn_version': current_sklearn,
    }


def check_model_freshness(
    metadata: dict[str, Any] | None,
    *,
    current_observation_count: int | None = None,
    latest_recorded_at: str | None = None,
) -> dict[str, Any]:
    """Assess whether a trained model is fresh or stale relative to age and new data."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get('created_at'), str):
        return {
            'status': 'unknown',
            'is_stale': False,
            'age_days': None,
            'new_observations_since_training': None,
            'reasons': [],
            'note': 'Model training timestamp is unavailable.',
        }

    now_utc = datetime.now(dt_timezone.utc)
    try:
        created_at = datetime.fromisoformat(metadata['created_at'])
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=dt_timezone.utc)
        age_days = max(0, int((now_utc - created_at).total_seconds() // 86400))
    except ValueError:
        return {
            'status': 'unknown',
            'is_stale': False,
            'age_days': None,
            'new_observations_since_training': None,
            'reasons': [],
            'note': 'Model training timestamp could not be parsed.',
        }

    reasons: list[str] = []
    if age_days >= MODEL_STALE_AFTER_DAYS:
        reasons.append(
            f'Model is {age_days} day(s) old (refresh threshold: {MODEL_STALE_AFTER_DAYS} days).'
        )

    new_obs = None
    trained_obs = metadata.get('training_observation_count')
    if current_observation_count is not None and isinstance(trained_obs, int):
        new_obs = max(0, int(current_observation_count) - trained_obs)
        if new_obs >= MODEL_STALE_NEW_OBSERVATIONS_THRESHOLD:
            reasons.append(
                f'{new_obs} new observation(s) recorded since training '
                f'(refresh threshold: {MODEL_STALE_NEW_OBSERVATIONS_THRESHOLD}).'
            )

    if isinstance(latest_recorded_at, str) and isinstance(metadata.get('train_cutoff_at'), str):
        try:
            latest_dt = datetime.fromisoformat(latest_recorded_at)
            cutoff_dt = datetime.fromisoformat(metadata['train_cutoff_at'])
            if latest_dt.tzinfo is None:
                latest_dt = latest_dt.replace(tzinfo=dt_timezone.utc)
            if cutoff_dt.tzinfo is None:
                cutoff_dt = cutoff_dt.replace(tzinfo=dt_timezone.utc)
            data_gap_days = int((latest_dt - cutoff_dt).total_seconds() // 86400)
            if data_gap_days >= MODEL_STALE_AFTER_DAYS and not any('day(s) old' in r for r in reasons):
                reasons.append(
                    f'Newest record is {data_gap_days} day(s) newer than the model training cutoff.'
                )
        except ValueError:
            pass

    is_stale = len(reasons) > 0
    if is_stale:
        note = 'Model may be outdated: ' + ' '.join(reasons)
        status = 'stale'
    else:
        note = (
            f'Model is current (trained {age_days} day(s) ago'
            + (f', {new_obs} new observation(s) since training' if new_obs is not None else '')
            + ').'
        )
        status = 'fresh'

    return {
        'status': status,
        'is_stale': is_stale,
        'age_days': age_days,
        'new_observations_since_training': new_obs,
        'reasons': reasons,
        'note': note,
    }


def _summarize_evaluation_for_registry(evaluation: Any) -> dict[str, Any] | None:
    if not isinstance(evaluation, dict):
        return None
    return {
        'mae': evaluation.get('mae'),
        'rmse': evaluation.get('rmse'),
        'r2': evaluation.get('r2'),
        'baseline_persistence_mae': evaluation.get('baseline_persistence_mae'),
        'baseline_mean_mae': evaluation.get('baseline_mean_mae'),
        'train_sample_count': evaluation.get('train_sample_count'),
        'test_sample_count': evaluation.get('test_sample_count'),
        'readiness_status': evaluation.get('readiness_status'),
        'evaluated_at': evaluation.get('evaluated_at'),
    }


def _verify_artifact_on_disk(
    artifact_path: Path,
    metadata: dict[str, Any],
    *,
    expected_algorithm: str,
) -> Pipeline:
    assert_safe_regular_file(artifact_path, max_bytes=MAX_MODEL_ARTIFACT_BYTES)
    artifact_bytes = artifact_path.read_bytes()

    expected_sha256 = str(metadata.get('artifact_sha256', ''))
    actual_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise UnsafeModelArtifactError('Model artifact SHA-256 integrity verification failed.')

    expected_hmac = str(metadata.get('artifact_hmac', ''))
    unsigned_metadata = {
        key: value for key, value in metadata.items() if key != 'artifact_hmac'
    }
    actual_hmac = _compute_artifact_hmac(artifact_bytes, unsigned_metadata)
    if not hmac.compare_digest(actual_hmac, expected_hmac):
        raise UnsafeModelArtifactError('Model artifact HMAC signature verification failed.')

    try:
        estimator = joblib.load(artifact_path)
    except Exception as error:
        raise UnsafeModelArtifactError(
            'Model artifact failed safe deserialization.'
        ) from error

    if not isinstance(estimator, Pipeline) or not estimator.steps:
        raise UnsafeModelArtifactError('Loaded model artifact is not a valid scikit-learn Pipeline.')

    expected_cls = _EXPECTED_FINAL_ESTIMATOR[expected_algorithm]
    if not isinstance(estimator.steps[-1][1], expected_cls):
        raise UnsafeModelArtifactError('Loaded model estimator class does not match metadata.')

    return estimator


def record_failed_training(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    algorithm: str,
    status: str = MODEL_STATUS_FAILED,
    reason: str = 'Training failed safely without modifying the active model.',
) -> dict[str, Any]:
    """Record a sanitized failed or interrupted training attempt without touching active models."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)

    storage = PrivateModelStorage()
    registry_rel = _registry_relative_path(user, spec.slug)
    lock_rel = _registry_lock_relative_path(user, spec.slug)
    entry = {
        'attempt_id': uuid.uuid4().hex[:12],
        'failed_at': timezone.now().isoformat(),
        'status': _sanitize_text(status, max_length=48),
        'reason': _sanitize_text(reason, max_length=240),
    }

    with storage_file_lock(
        storage,
        lock_rel,
        timeout_seconds=REGISTRY_LOCK_TIMEOUT_SECONDS,
    ):
        registry_path = resolve_model_storage_path(storage, registry_rel)
        registry = _read_registry_unlocked(storage, registry_rel)
        algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))
        failed = [entry] + algo_entry['failed_attempts']
        algo_entry['failed_attempts'] = failed[:MAX_FAILED_TRAINING_RECORDS]
        registry['schema_version'] = REGISTRY_SCHEMA_VERSION
        registry['algorithms'][algorithm] = algo_entry
        _write_json_file(registry_path, registry)

    return entry


def save_model_artifact(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    algorithm: str,
    estimator: Pipeline,
    metadata: dict[str, Any],
    version_id: str | None = None,
) -> dict[str, Any]:
    """Persist a locally trained Pipeline atomically with verification and safe replacement."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)

    if not isinstance(estimator, Pipeline):
        raise ValidationError('Model artifacts must be scikit-learn Pipeline instances.')
    expected_cls = _EXPECTED_FINAL_ESTIMATOR[algorithm]
    if not estimator.steps or not isinstance(estimator.steps[-1][1], expected_cls):
        raise ValidationError(f'Pipeline final step must be an instance of {expected_cls.__name__}.')

    # Guard against accidental raw data keys being passed into artifact metadata.
    forbidden = _FORBIDDEN_METADATA_KEYS.intersection(metadata.keys())
    if forbidden:
        raise ValidationError('Model metadata must not contain raw health dataset fields.')

    storage = PrivateModelStorage()
    owner_hash = owner_storage_directory(user.pk)
    resolved_version_id = (
        _validate_version_id(version_id)
        if version_id is not None
        else generate_model_version_id()
    )

    version_rel_dir = f'{owner_hash}/{spec.slug}/{resolved_version_id}'
    artifact_rel_path = f'{version_rel_dir}/model.joblib'
    metadata_rel_path = f'{version_rel_dir}/metadata.json'

    version_dir = resolve_model_storage_path(storage, version_rel_dir)
    artifact_path = resolve_model_storage_path(storage, artifact_rel_path)
    metadata_path = resolve_model_storage_path(storage, metadata_rel_path)
    version_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=version_dir,
        prefix='tmp_',
        suffix='.joblib',
        delete=False,
    ) as tmp_artifact:
        tmp_artifact_path = Path(tmp_artifact.name)

    try:
        joblib.dump(estimator, tmp_artifact_path, compress=3)
        with tmp_artifact_path.open('r+b') as handle:
            handle.flush()
            os.fsync(handle.fileno())
        assert_safe_regular_file(tmp_artifact_path, max_bytes=MAX_MODEL_ARTIFACT_BYTES)
        artifact_bytes = tmp_artifact_path.read_bytes()
        artifact_sha256 = hashlib.sha256(artifact_bytes).hexdigest()

        created_at = timezone.now().isoformat()
        clean_metadata = {
            'version_id': resolved_version_id,
            'owner_hash': owner_hash,
            'metric_key': spec.key,
            'metric_label': spec.label,
            'unit': spec.unit,
            'algorithm': algorithm,
            'algorithm_label': ALGORITHM_LABELS[algorithm],
            'estimator_class': expected_cls.__name__,
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'sklearn_version': sklearn.__version__,
            'created_at': created_at,
            'lifecycle_status': MODEL_STATUS_VERIFIED,
            'artifact_filename': 'model.joblib',
            'artifact_sha256': artifact_sha256,
            **metadata,
        }
        artifact_hmac = _compute_artifact_hmac(artifact_bytes, clean_metadata)
        signed_metadata = {
            **clean_metadata,
            'artifact_hmac': artifact_hmac,
        }

        validate_model_metadata(
            signed_metadata,
            expected_owner_hash=owner_hash,
            expected_metric_key=spec.key,
            expected_unit=spec.unit,
            expected_algorithm=algorithm,
            require_signature=True,
        )

        tmp_artifact_path.replace(artifact_path)
        _write_json_file(metadata_path, signed_metadata)

        # Safe replacement verification: confirm newly persisted file loads cleanly
        # and passes SHA-256 + HMAC before updating registry active_version.
        _verify_artifact_on_disk(
            artifact_path,
            signed_metadata,
            expected_algorithm=algorithm,
        )
    except Exception:
        tmp_artifact_path.unlink(missing_ok=True)
        if version_dir.exists() and not version_dir.is_symlink():
            shutil.rmtree(version_dir, ignore_errors=True)
        raise

    registry_rel = _registry_relative_path(user, spec.slug)
    lock_rel = _registry_lock_relative_path(user, spec.slug)
    with storage_file_lock(
        storage,
        lock_rel,
        timeout_seconds=REGISTRY_LOCK_TIMEOUT_SECONDS,
    ):
        registry_path = resolve_model_storage_path(storage, registry_rel)
        registry = _read_registry_unlocked(storage, registry_rel)
        algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))
        previous_active = algo_entry['active_version']

        versions: list[dict[str, Any]] = []
        for entry in algo_entry['versions']:
            if entry.get('version_id') == resolved_version_id:
                continue
            updated = dict(entry)
            if updated.get('version_id') == previous_active and updated.get('lifecycle_status') == MODEL_STATUS_ACTIVE:
                updated['lifecycle_status'] = MODEL_STATUS_VERIFIED
                updated['replaced_by'] = resolved_version_id
            versions.append(updated)

        eval_payload = signed_metadata.get('evaluation')
        versions.insert(
            0,
            {
                'version_id': resolved_version_id,
                'created_at': signed_metadata['created_at'],
                'lifecycle_status': MODEL_STATUS_ACTIVE,
                'verified': True,
                'readiness_status': (
                    eval_payload.get('readiness_status')
                    if isinstance(eval_payload, dict)
                    else signed_metadata.get('status')
                ),
                'evaluation_summary': _summarize_evaluation_for_registry(eval_payload),
                'training_observation_count': signed_metadata.get('training_observation_count'),
                'feature_schema_version': signed_metadata.get('feature_schema_version'),
                'sklearn_version': signed_metadata.get('sklearn_version'),
                'retired_at': None,
                'retirement_reason': None,
                'replaced_by': None,
                'rollback_from': None,
            },
        )

        # Retain active version plus newest others up to MAX_VERSIONS_PER_METRIC_ALGORITHM.
        if len(versions) > MAX_VERSIONS_PER_METRIC_ALGORITHM:
            active_entries = [v for v in versions if v.get('version_id') == resolved_version_id]
            non_active = [v for v in versions if v.get('version_id') != resolved_version_id]
            # Prefer keeping non-retired verified models for rollback before retired entries.
            non_retired = [v for v in non_active if v.get('lifecycle_status') != MODEL_STATUS_RETIRED]
            retired = [v for v in non_active if v.get('lifecycle_status') == MODEL_STATUS_RETIRED]
            allowed_others = max(0, MAX_VERSIONS_PER_METRIC_ALGORITHM - len(active_entries))
            ordered_others = non_retired + retired
            kept_others = ordered_others[:allowed_others]
            obsolete = ordered_others[allowed_others:]
            kept_ids = {v['version_id'] for v in active_entries + kept_others}
            retained = [v for v in versions if v['version_id'] in kept_ids]
        else:
            retained = versions
            obsolete = []

        for old in obsolete:
            old_id = old.get('version_id')
            if isinstance(old_id, str) and _VERSION_ID_RE.fullmatch(old_id):
                old_dir = resolve_model_storage_path(
                    storage,
                    f'{owner_hash}/{spec.slug}/{old_id}',
                )
                if old_dir.exists() and old_dir.is_dir() and not old_dir.is_symlink():
                    shutil.rmtree(old_dir, ignore_errors=True)

        registry['schema_version'] = REGISTRY_SCHEMA_VERSION
        registry['algorithms'][algorithm] = {
            'active_version': resolved_version_id,
            'versions': retained,
            'failed_attempts': algo_entry['failed_attempts'],
        }
        _write_json_file(registry_path, registry)

    return signed_metadata


def load_model_metadata(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    algorithm: str,
    version_id: str | None = None,
) -> dict[str, Any] | None:
    """Load and validate signed metadata for an owner's model without deserializing joblib."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)

    storage = PrivateModelStorage()
    owner_hash = owner_storage_directory(user.pk)
    registry_rel = _registry_relative_path(user, spec.slug)
    registry = _read_registry_unlocked(storage, registry_rel)
    algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))

    target_version = version_id or algo_entry.get('active_version')
    if not target_version:
        return None
    target_version = _validate_version_id(target_version)

    metadata_rel = f'{owner_hash}/{spec.slug}/{target_version}/metadata.json'
    metadata_path = resolve_model_storage_path(storage, metadata_rel)
    if not metadata_path.exists():
        return None
    assert_safe_regular_file(metadata_path, max_bytes=MAX_METADATA_BYTES)
    try:
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise UnsafeModelArtifactError('Model metadata file is corrupted or unreadable.') from error

    return validate_model_metadata(
        metadata,
        expected_owner_hash=owner_hash,
        expected_metric_key=spec.key,
        expected_unit=spec.unit,
        expected_algorithm=algorithm,
        require_signature=True,
    )


def load_model_artifact(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    algorithm: str,
    version_id: str | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Verify ownership, path safety, schema, SHA-256, and HMAC before loading an artifact."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)

    metadata = load_model_metadata(
        user,
        metric_key=metric_key,
        algorithm=algorithm,
        version_id=version_id,
    )
    if metadata is None:
        raise FileNotFoundError(
            f'No trained {ALGORITHM_LABELS[algorithm]} artifact found for {spec.label}.'
        )

    compatibility = check_model_compatibility(
        metadata,
        metric_key=spec.key,
        algorithm=algorithm,
    )
    if not compatibility['compatible']:
        raise UnsafeModelArtifactError(
            'Model compatibility check failed: ' + ' '.join(compatibility['issues'])
        )

    active_version = _validate_version_id(str(metadata.get('version_id', '')))
    owner_hash = owner_storage_directory(user.pk)
    storage = PrivateModelStorage()
    artifact_rel = f'{owner_hash}/{spec.slug}/{active_version}/model.joblib'
    artifact_path = resolve_model_storage_path(storage, artifact_rel)
    if not artifact_path.exists():
        raise FileNotFoundError('Model artifact file is missing from private storage.')

    estimator = _verify_artifact_on_disk(
        artifact_path,
        metadata,
        expected_algorithm=algorithm,
    )
    return estimator, metadata


def list_model_version_history(
    user: AbstractBaseUser,
    metric_key: str,
    algorithm: str,
) -> dict[str, Any]:
    """Return owner-scoped version history, compatibility, and failed training logs."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)

    storage = PrivateModelStorage()
    registry_rel = _registry_relative_path(user, spec.slug)
    registry = _read_registry_unlocked(storage, registry_rel)
    algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))
    active_version = algo_entry['active_version']

    enriched_versions: list[dict[str, Any]] = []
    for entry in algo_entry['versions']:
        vid = entry['version_id']
        compat = None
        eval_summary = entry.get('evaluation_summary')
        integrity_ok = True
        integrity_error = None
        try:
            meta = load_model_metadata(
                user,
                metric_key=spec.key,
                algorithm=algorithm,
                version_id=vid,
            )
            if meta is None:
                integrity_ok = False
                integrity_error = 'Metadata file missing.'
            else:
                compat = check_model_compatibility(
                    meta,
                    metric_key=spec.key,
                    algorithm=algorithm,
                )
                if eval_summary is None:
                    eval_summary = _summarize_evaluation_for_registry(meta.get('evaluation'))
        except (UnsafeModelArtifactError, UnsafeModelStoragePath, ValueError, OSError) as error:
            integrity_ok = False
            integrity_error = _sanitize_text(str(error), max_length=160)

        lifecycle_status = entry.get('lifecycle_status')
        if vid == active_version and lifecycle_status != MODEL_STATUS_RETIRED:
            lifecycle_status = MODEL_STATUS_ACTIVE
        enriched_versions.append(
            {
                'version_id': vid,
                'created_at': entry.get('created_at'),
                'lifecycle_status': lifecycle_status,
                'is_active': vid == active_version,
                'verified': bool(entry.get('verified', True)) and integrity_ok,
                'integrity_ok': integrity_ok,
                'integrity_error': integrity_error,
                'compatible': bool(compat and compat.get('compatible')) if compat else False,
                'compatibility': compat,
                'readiness_status': entry.get('readiness_status'),
                'evaluation_summary': eval_summary,
                'training_observation_count': entry.get('training_observation_count'),
                'retired_at': entry.get('retired_at'),
                'retirement_reason': entry.get('retirement_reason'),
                'replaced_by': entry.get('replaced_by'),
                'rollback_from': entry.get('rollback_from'),
                'can_rollback': (
                    vid != active_version
                    and lifecycle_status != MODEL_STATUS_RETIRED
                    and integrity_ok
                    and bool(compat and compat.get('compatible'))
                ),
                'can_retire': lifecycle_status != MODEL_STATUS_RETIRED,
            }
        )

    return {
        'metric_key': spec.key,
        'metric_label': spec.label,
        'unit': spec.unit,
        'algorithm': algorithm,
        'algorithm_label': ALGORITHM_LABELS[algorithm],
        'active_version': active_version,
        'versions': enriched_versions,
        'failed_attempts': algo_entry['failed_attempts'],
        'training_in_progress': is_training_in_progress(user, spec.key, algorithm),
    }


def rollback_model_version(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    algorithm: str,
    target_version_id: str,
) -> dict[str, Any]:
    """Safely roll back the active model to a previously verified, non-retired version."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)
    target_vid = _validate_version_id(target_version_id)

    # Fully verify target artifact BEFORE acquiring lock or mutating registry.
    try:
        _, target_meta = load_model_artifact(
            user,
            metric_key=spec.key,
            algorithm=algorithm,
            version_id=target_vid,
        )
    except FileNotFoundError as error:
        raise ModelLifecycleError(
            f'Target version "{target_vid}" does not exist for {spec.label}.'
        ) from error
    except (UnsafeModelArtifactError, UnsafeModelStoragePath) as error:
        raise ModelLifecycleError(
            f'Cannot roll back to "{target_vid}": verification failed ({error}).'
        ) from error

    storage = PrivateModelStorage()
    registry_rel = _registry_relative_path(user, spec.slug)
    lock_rel = _registry_lock_relative_path(user, spec.slug)

    with storage_file_lock(
        storage,
        lock_rel,
        timeout_seconds=REGISTRY_LOCK_TIMEOUT_SECONDS,
    ):
        registry_path = resolve_model_storage_path(storage, registry_rel)
        registry = _read_registry_unlocked(storage, registry_rel)
        algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))
        previous_active = algo_entry['active_version']

        target_entry = next(
            (item for item in algo_entry['versions'] if item['version_id'] == target_vid),
            None,
        )
        if target_entry is None:
            raise ModelLifecycleError(
                f'Target version "{target_vid}" is not registered for this owner and metric.'
            )
        if target_entry.get('lifecycle_status') == MODEL_STATUS_RETIRED:
            raise ModelLifecycleError(
                f'Cannot roll back to retired version "{target_vid}".'
            )
        if previous_active == target_vid:
            return {
                'status': 'already_active',
                'metric_key': spec.key,
                'algorithm': algorithm,
                'active_version': target_vid,
                'previous_version': previous_active,
                'message': f'Version {target_vid} is already the active model.',
            }

        updated_versions: list[dict[str, Any]] = []
        for item in algo_entry['versions']:
            copy_item = dict(item)
            if copy_item['version_id'] == target_vid:
                copy_item['lifecycle_status'] = MODEL_STATUS_ACTIVE
                copy_item['rollback_from'] = previous_active
                copy_item['verified'] = True
            elif copy_item['version_id'] == previous_active and copy_item.get('lifecycle_status') == MODEL_STATUS_ACTIVE:
                copy_item['lifecycle_status'] = MODEL_STATUS_VERIFIED
            updated_versions.append(copy_item)

        registry['schema_version'] = REGISTRY_SCHEMA_VERSION
        registry['algorithms'][algorithm] = {
            'active_version': target_vid,
            'versions': updated_versions,
            'failed_attempts': algo_entry['failed_attempts'],
        }
        _write_json_file(registry_path, registry)

    return {
        'status': 'rolled_back',
        'metric_key': spec.key,
        'algorithm': algorithm,
        'algorithm_label': ALGORITHM_LABELS[algorithm],
        'active_version': target_vid,
        'previous_version': previous_active,
        'created_at': target_meta.get('created_at'),
        'message': (
            f'Rolled back {ALGORITHM_LABELS[algorithm]} for {spec.label} '
            f'from {previous_active or "none"} to verified version {target_vid}.'
        ),
    }


def retire_model_version(
    user: AbstractBaseUser,
    *,
    metric_key: str,
    algorithm: str,
    target_version_id: str,
    reason: str = '',
) -> dict[str, Any]:
    """Perform controlled retirement of a model version without deleting audit metadata."""
    _require_authenticated_user(user)
    spec = validate_metric_key(metric_key)
    _validate_algorithm(algorithm)
    target_vid = _validate_version_id(target_version_id)
    clean_reason = _sanitize_text(reason or 'Retired by owner.', max_length=200)

    storage = PrivateModelStorage()
    registry_rel = _registry_relative_path(user, spec.slug)
    lock_rel = _registry_lock_relative_path(user, spec.slug)

    with storage_file_lock(
        storage,
        lock_rel,
        timeout_seconds=REGISTRY_LOCK_TIMEOUT_SECONDS,
    ):
        registry_path = resolve_model_storage_path(storage, registry_rel)
        registry = _read_registry_unlocked(storage, registry_rel)
        algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))
        previous_active = algo_entry['active_version']

        target_entry = next(
            (item for item in algo_entry['versions'] if item['version_id'] == target_vid),
            None,
        )
        if target_entry is None:
            raise ModelLifecycleError(
                f'Model version "{target_vid}" is not registered for this owner and metric.'
            )
        if target_entry.get('lifecycle_status') == MODEL_STATUS_RETIRED:
            return {
                'status': 'already_retired',
                'metric_key': spec.key,
                'algorithm': algorithm,
                'version_id': target_vid,
                'active_version': previous_active,
                'message': f'Version {target_vid} is already retired.',
            }

        retired_at = timezone.now().isoformat()
        updated_versions: list[dict[str, Any]] = []
        for item in algo_entry['versions']:
            copy_item = dict(item)
            if copy_item['version_id'] == target_vid:
                copy_item['lifecycle_status'] = MODEL_STATUS_RETIRED
                copy_item['retired_at'] = retired_at
                copy_item['retirement_reason'] = clean_reason
            updated_versions.append(copy_item)

        new_active = None if previous_active == target_vid else previous_active
        registry['schema_version'] = REGISTRY_SCHEMA_VERSION
        registry['algorithms'][algorithm] = {
            'active_version': new_active,
            'versions': updated_versions,
            'failed_attempts': algo_entry['failed_attempts'],
        }
        _write_json_file(registry_path, registry)

    return {
        'status': 'retired',
        'metric_key': spec.key,
        'algorithm': algorithm,
        'algorithm_label': ALGORITHM_LABELS[algorithm],
        'version_id': target_vid,
        'was_active': previous_active == target_vid,
        'active_version': new_active,
        'retired_at': retired_at,
        'retirement_reason': clean_reason,
        'message': (
            f'Retired {ALGORITHM_LABELS[algorithm]} version {target_vid} for {spec.label}.'
            + (
                ' No active model is now selected; roll back to a verified version or retrain.'
                if previous_active == target_vid
                else ''
            )
        ),
    }


def list_user_model_statuses(
    user: AbstractBaseUser,
    *,
    dataset_stats: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return owner-scoped model registry metadata and lifecycle state across metrics."""
    _require_authenticated_user(user)
    storage = PrivateModelStorage()
    statuses: dict[str, dict[str, Any]] = {}

    for metric_key, spec in SUPPORTED_ML_METRICS.items():
        metric_models: dict[str, Any] = {}
        stats = (dataset_stats or {}).get(metric_key) or {}
        registry = _read_registry_unlocked(
            storage,
            _registry_relative_path(user, spec.slug),
        )
        for algorithm in _EXPECTED_FINAL_ESTIMATOR:
            algo_entry = _normalize_algo_entry(registry['algorithms'].get(algorithm))
            active_vid = algo_entry['active_version']
            metadata = None
            integrity_error = None
            if active_vid:
                try:
                    metadata = load_model_metadata(
                        user,
                        metric_key=metric_key,
                        algorithm=algorithm,
                        version_id=active_vid,
                    )
                except (UnsafeModelArtifactError, UnsafeModelStoragePath, ValueError, OSError) as error:
                    metadata = None
                    integrity_error = _sanitize_text(str(error), max_length=160)

            has_retired = any(
                v.get('lifecycle_status') == MODEL_STATUS_RETIRED
                for v in algo_entry['versions']
            )
            has_rollback_candidate = any(
                v.get('version_id') != active_vid
                and v.get('lifecycle_status') != MODEL_STATUS_RETIRED
                for v in algo_entry['versions']
            )
            in_progress = is_training_in_progress(user, metric_key, algorithm)

            if metadata is not None:
                compat = check_model_compatibility(
                    metadata,
                    metric_key=metric_key,
                    algorithm=algorithm,
                )
                freshness = check_model_freshness(
                    metadata,
                    current_observation_count=stats.get('observation_count'),
                    latest_recorded_at=stats.get('end_recorded_at'),
                )
                metric_models[algorithm] = {
                    'trained': True,
                    'lifecycle_status': (
                        MODEL_STATUS_ACTIVE
                        if compat['compatible']
                        else 'incompatible'
                    ),
                    'version_id': metadata.get('version_id'),
                    'created_at': metadata.get('created_at'),
                    'algorithm_label': metadata.get('algorithm_label'),
                    'evaluation': metadata.get('evaluation'),
                    'training_observation_count': metadata.get('training_observation_count'),
                    'version_count': len(algo_entry['versions']),
                    'failed_attempt_count': len(algo_entry['failed_attempts']),
                    'failed_attempts': algo_entry['failed_attempts'],
                    'compatibility': compat,
                    'freshness': freshness,
                    'has_retired_versions': has_retired,
                    'has_rollback_candidate': has_rollback_candidate,
                    'training_in_progress': in_progress,
                    'integrity_error': None,
                }
            else:
                if integrity_error:
                    lifecycle_status = 'corrupted'
                elif active_vid is None and has_retired:
                    lifecycle_status = MODEL_STATUS_RETIRED
                else:
                    lifecycle_status = 'untrained'

                metric_models[algorithm] = {
                    'trained': False,
                    'lifecycle_status': lifecycle_status,
                    'version_id': None,
                    'created_at': None,
                    'algorithm_label': ALGORITHM_LABELS[algorithm],
                    'evaluation': None,
                    'training_observation_count': 0,
                    'version_count': len(algo_entry['versions']),
                    'failed_attempt_count': len(algo_entry['failed_attempts']),
                    'failed_attempts': algo_entry['failed_attempts'],
                    'compatibility': None,
                    'freshness': None,
                    'has_retired_versions': has_retired,
                    'has_rollback_candidate': has_rollback_candidate,
                    'training_in_progress': in_progress,
                    'integrity_error': integrity_error,
                }
        statuses[metric_key] = metric_models

    return statuses
