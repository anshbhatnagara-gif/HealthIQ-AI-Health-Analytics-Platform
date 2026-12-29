from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import stat
import threading
import time
import uuid
from datetime import datetime, timezone as dt_timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from django.conf import settings
from django.core.exceptions import SuspiciousFileOperation
from django.core.files.storage import FileSystemStorage
from django.utils.deconstruct import deconstructible


class UnsafeModelStoragePath(ValueError):
    """Raised when a model artifact or metadata path violates private containment."""


class TrainingAlreadyInProgressError(RuntimeError):
    """Raised when a duplicate concurrent training request targets the same owner/metric/algorithm."""


class ModelStorageLockTimeoutError(TimeoutError):
    """Raised when an atomic registry or storage lock cannot be acquired in time."""


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _get_thread_lock(key: str) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


def _read_lock_metadata(lock_path: Path) -> dict | None:
    try:
        if lock_path.is_symlink() or not lock_path.is_file():
            return None
        raw = lock_path.read_text(encoding='utf-8')
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _is_lock_stale(lock_path: Path, stale_after_seconds: float) -> bool:
    meta = _read_lock_metadata(lock_path)
    if meta and isinstance(meta.get('started_at'), str):
        try:
            started = datetime.fromisoformat(meta['started_at'])
            if started.tzinfo is None:
                started = started.replace(tzinfo=dt_timezone.utc)
            age = (datetime.now(dt_timezone.utc) - started).total_seconds()
            return age >= stale_after_seconds
        except ValueError:
            pass
    try:
        age = time.time() - lock_path.stat().st_mtime
        return age >= stale_after_seconds
    except OSError:
        return False


def _try_create_lock_file(lock_path: Path, payload: dict) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_symlink():
        raise UnsafeModelStoragePath('Symlinks are not allowed as lock files.')
    try:
        fd = os.open(
            str(lock_path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
    except FileExistsError:
        return False
    try:
        content = json.dumps(payload, sort_keys=True).encode('utf-8')
        os.write(fd, content)
        os.fsync(fd)
    finally:
        os.close(fd)
    return True


def _release_lock_file(lock_path: Path, token: str) -> None:
    if lock_path.is_symlink():
        return
    meta = _read_lock_metadata(lock_path)
    if meta is not None and meta.get('token') != token:
        return
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        pass


@contextmanager
def storage_file_lock(
    storage: FileSystemStorage,
    rel_path: str,
    *,
    timeout_seconds: float = 15.0,
    stale_after_seconds: float = 120.0,
    poll_interval_seconds: float = 0.02,
):
    """Acquire an in-process + cross-process atomic lock file inside PrivateModelStorage."""
    lock_path = resolve_model_storage_path(storage, rel_path)
    thread_lock = _get_thread_lock(str(lock_path))
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    remaining = max(0.1, deadline - time.monotonic())
    if not thread_lock.acquire(timeout=remaining):
        raise ModelStorageLockTimeoutError('Timed out waiting for in-process storage lock.')

    token = uuid.uuid4().hex
    payload = {
        'token': token,
        'pid': os.getpid(),
        'started_at': datetime.now(dt_timezone.utc).isoformat(),
    }
    acquired = False
    try:
        while time.monotonic() <= deadline:
            if _try_create_lock_file(lock_path, payload):
                acquired = True
                break
            if _is_lock_stale(lock_path, stale_after_seconds):
                try:
                    if not lock_path.is_symlink():
                        lock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            time.sleep(poll_interval_seconds)

        if not acquired:
            raise ModelStorageLockTimeoutError('Timed out waiting for model registry lock.')
        yield lock_path
    finally:
        if acquired:
            _release_lock_file(lock_path, token)
        thread_lock.release()


def try_acquire_exclusive_lock(
    storage: FileSystemStorage,
    rel_path: str,
    *,
    stale_after_seconds: float = 300.0,
    metadata: dict | None = None,
) -> tuple[Path, str, bool]:
    """Non-blocking exclusive lock acquisition used to guard duplicate training runs.

    Returns (lock_path, token, stale_lock_recovered). Raises TrainingAlreadyInProgressError
    if another non-stale run holds the lock.
    """
    lock_path = resolve_model_storage_path(storage, rel_path)
    token = uuid.uuid4().hex
    payload = {
        'token': token,
        'pid': os.getpid(),
        'started_at': datetime.now(dt_timezone.utc).isoformat(),
        **(metadata or {}),
    }
    recovered = False

    if _try_create_lock_file(lock_path, payload):
        return lock_path, token, recovered

    if _is_lock_stale(lock_path, stale_after_seconds):
        recovered = True
        if lock_path.is_symlink():
            raise UnsafeModelStoragePath('Symlinks are not allowed as lock files.')
        try:
            lock_path.unlink(missing_ok=True)
        except OSError as error:
            raise TrainingAlreadyInProgressError(
                'A previous training lock could not be safely cleared.'
            ) from error
        if _try_create_lock_file(lock_path, payload):
            return lock_path, token, recovered

    raise TrainingAlreadyInProgressError(
        'A training job for this metric and algorithm is already in progress.'
    )


def release_exclusive_lock(lock_path: Path, token: str) -> None:
    """Safely release a lock acquired via try_acquire_exclusive_lock."""
    _release_lock_file(lock_path, token)


def is_exclusive_lock_active(
    storage: FileSystemStorage,
    rel_path: str,
    *,
    stale_after_seconds: float = 300.0,
) -> bool:
    """Return True if a non-stale training lock currently exists."""
    lock_path = resolve_model_storage_path(storage, rel_path)
    if not lock_path.exists():
        return False
    if lock_path.is_symlink():
        raise UnsafeModelStoragePath('Symlinks are not allowed as lock files.')
    return not _is_lock_stale(lock_path, stale_after_seconds)


def get_ml_models_root() -> Path:
    configured = getattr(settings, 'ML_MODELS_ROOT', None)
    if configured is not None:
        return Path(configured)
    return Path(settings.BASE_DIR) / 'private_ml_models'


def owner_storage_directory(user_id: int | str) -> str:
    return hashlib.sha256(str(user_id).encode('utf-8')).hexdigest()


def resolve_model_storage_path(storage: FileSystemStorage, name: str) -> Path:
    """Resolve a relative artifact path strictly within PrivateModelStorage."""
    if (
        not isinstance(name, str)
        or not name
        or '\x00' in name
        or '\\' in name
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive
        or any(part in {'', '.', '..'} for part in name.split('/'))
    ):
        raise UnsafeModelStoragePath('The model storage path is not a safe relative path.')

    root = Path(storage.location).absolute()
    try:
        target = Path(storage.path(name))
        relative = target.relative_to(root)
    except (OSError, ValueError, SuspiciousFileOperation) as error:
        raise UnsafeModelStoragePath(
            'The model storage path is outside its configured root.'
        ) from error

    if not relative.parts:
        raise UnsafeModelStoragePath('The model storage path cannot be the storage root.')

    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise UnsafeModelStoragePath('Symlinks are not allowed in model storage paths.')

    resolved_root = root.resolve()
    resolved_target = target.resolve(strict=False)
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as error:
        raise UnsafeModelStoragePath(
            'The model storage path resolves outside its configured root.'
        ) from error
    if resolved_target == resolved_root:
        raise UnsafeModelStoragePath('The model storage path cannot be the storage root.')
    return resolved_target


def assert_safe_regular_file(path: Path, *, max_bytes: int) -> None:
    """Verify an existing model artifact is a regular non-symlink file within size bounds."""
    if path.is_symlink():
        raise UnsafeModelStoragePath('Symlink model artifacts are prohibited.')
    file_stat = path.stat()
    if not stat.S_ISREG(file_stat.st_mode):
        raise UnsafeModelStoragePath('Only regular model artifact files can be read.')
    if file_stat.st_size <= 0 or file_stat.st_size > max_bytes:
        raise UnsafeModelStoragePath(
            'The model artifact file size is outside allowed bounds.'
        )


def delete_owner_model_storage(user_id: int | str) -> bool:
    """Delete an owner's private ML storage directory safely (used during account deletion)."""
    storage = PrivateModelStorage()
    owner_dir_name = owner_storage_directory(user_id)
    target = resolve_model_storage_path(storage, owner_dir_name)
    if not target.exists():
        return False
    if target.is_symlink() or not target.is_dir():
        raise UnsafeModelStoragePath('Owner ML storage target is not a safe directory.')
    for child in target.rglob('*'):
        if child.is_symlink():
            raise UnsafeModelStoragePath('Symlinks are not allowed in model storage.')
    shutil.rmtree(target)
    return True


@deconstructible
class PrivateModelStorage(FileSystemStorage):
    """Owner-isolated private storage for locally trained ML artifacts and metadata."""

    def __init__(self):
        super().__init__(
            location=get_ml_models_root(),
            file_permissions_mode=0o600,
            directory_permissions_mode=0o700,
        )

    def url(self, name):
        raise ValueError('Private ML model artifacts are not accessible through URLs.')
