import stat
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath

from django.conf import settings
from django.core.exceptions import SuspiciousFileOperation
from django.core.files.storage import FileSystemStorage
from django.utils.deconstruct import deconstructible


class UnsafeStoragePath(ValueError):
    pass


def resolve_storage_path(storage: FileSystemStorage, name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name
        or '\x00' in name
        or '\\' in name
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive
        or any(part in {'', '.', '..'} for part in name.split('/'))
    ):
        raise UnsafeStoragePath('The storage path is not a safe relative path.')

    root = Path(storage.location).absolute()
    try:
        target = Path(storage.path(name))
        relative = target.relative_to(root)
    except (OSError, ValueError, SuspiciousFileOperation) as error:
        raise UnsafeStoragePath(
            'The storage path is outside its configured root.'
        ) from error

    if not relative.parts:
        raise UnsafeStoragePath('The storage path cannot be the storage root.')

    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise UnsafeStoragePath('Symlinks are not allowed in storage paths.')

    resolved_root = root.resolve()
    resolved_target = target.resolve(strict=False)
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as error:
        raise UnsafeStoragePath(
            'The storage path resolves outside its configured root.'
        ) from error
    if resolved_target == resolved_root:
        raise UnsafeStoragePath('The storage path cannot be the storage root.')
    return resolved_target


def delete_storage_file(storage: FileSystemStorage, name: str) -> bool:
    path = resolve_storage_path(storage, name)
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(file_stat.st_mode):
        raise UnsafeStoragePath('Only regular files can be removed.')

    storage.delete(name)
    try:
        path.stat()
    except FileNotFoundError:
        return True
    raise OSError('A storage file remained after deletion.')


@deconstructible
class PrivateReportStorage(FileSystemStorage):
    def __init__(self):
        configured = getattr(settings, 'PRIVATE_REPORTS_ROOT', None)
        location = (
            Path(configured)
            if configured is not None
            else Path(settings.BASE_DIR) / 'private_report_uploads'
        )
        super().__init__(
            location=location,
            file_permissions_mode=0o600,
            directory_permissions_mode=0o700,
        )

    def url(self, name):
        raise ValueError('Private health reports are not accessible through URLs.')
