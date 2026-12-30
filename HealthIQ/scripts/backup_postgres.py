#!/usr/bin/env python3
"""Secure PostgreSQL backup utility for HealthIQ (no Docker required).

Creates timestamped custom-format `pg_dump` backups with SHA-256 manifest
verification, owner-only file permissions (0600 on POSIX), integrity checks via
`pg_restore --list`, and configurable retention pruning.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

_SAFE_DB_NAME_RE = re.compile(r'^[A-Za-z0-9_.-]{1,63}$')
_BACKUP_PREFIX = 'healthiq_pg_'
_BACKUP_SUFFIX = '.dump'


class BackupError(RuntimeError):
    """Raised when a PostgreSQL backup or integrity verification step fails."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_db_settings(
    *,
    name: str,
    user: str,
    password: str,
    host: str,
    port: str,
) -> None:
    if not name or not _SAFE_DB_NAME_RE.fullmatch(name):
        raise BackupError('DJANGO_DB_NAME must be a valid PostgreSQL database name.')
    if not user or not password or not host:
        raise BackupError(
            'DJANGO_DB_USER, DJANGO_DB_PASSWORD, and DJANGO_DB_HOST must be configured.'
        )
    try:
        port_num = int(port)
    except ValueError as error:
        raise BackupError('DJANGO_DB_PORT must be a valid integer.') from error
    if not 1 <= port_num <= 65535:
        raise BackupError('DJANGO_DB_PORT must be between 1 and 65535.')


def _pg_env(password: str, sslmode: str) -> dict[str, str]:
    env = dict(os.environ)
    env['PGPASSWORD'] = password
    env['PGSSLMODE'] = sslmode
    return env


def verify_backup_integrity(backup_path: Path, *, manifest_path: Path | None = None) -> dict:
    """Verify backup file is a regular non-symlink file, matches SHA-256, and passes pg_restore --list."""
    if backup_path.is_symlink() or not backup_path.is_file():
        raise BackupError('Backup target must be a regular non-symlink file.')
    if backup_path.stat().st_size <= 0:
        raise BackupError('Backup file is empty.')

    actual_sha256 = _sha256_file(backup_path)
    meta_file = manifest_path or backup_path.with_suffix(backup_path.suffix + '.sha256.json')
    if meta_file.exists():
        if meta_file.is_symlink() or not meta_file.is_file():
            raise BackupError('Backup manifest must be a regular non-symlink file.')
        manifest = json.loads(meta_file.read_text(encoding='utf-8'))
        expected = str(manifest.get('sha256', ''))
        if not expected or actual_sha256 != expected:
            raise BackupError('Backup SHA-256 checksum verification failed.')

    proc = subprocess.run(
        ['pg_restore', '--list', str(backup_path)],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if proc.returncode != 0:
        raise BackupError('Backup archive failed pg_restore --list verification.')

    return {
        'path': str(backup_path),
        'size_bytes': backup_path.stat().st_size,
        'sha256': actual_sha256,
        'verified': True,
    }


def prune_old_backups(backup_dir: Path, *, retention_days: int) -> int:
    """Delete timestamped HealthIQ backups older than retention_days."""
    if retention_days <= 0 or not backup_dir.exists():
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    removed = 0
    for item in backup_dir.iterdir():
        if item.is_symlink() or not item.is_file():
            continue
        if not (item.name.startswith(_BACKUP_PREFIX) and item.name.endswith(_BACKUP_SUFFIX)):
            continue
        mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc)
        if mtime < cutoff:
            manifest = item.with_suffix(item.suffix + '.sha256.json')
            item.unlink(missing_ok=True)
            if manifest.exists() and not manifest.is_symlink():
                manifest.unlink(missing_ok=True)
            removed += 1
    return removed


def create_postgres_backup(
    *,
    backup_dir: Path,
    retention_days: int = 14,
    db_name: str,
    db_user: str,
    db_password: str,
    db_host: str,
    db_port: str = '5432',
    db_sslmode: str = 'require',
) -> dict:
    """Run pg_dump into a temp file, verify integrity, atomically promote, and prune old backups."""
    _validate_db_settings(
        name=db_name,
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port,
    )
    if retention_days < 0:
        raise BackupError('retention_days must be zero or positive.')

    backup_dir.mkdir(parents=True, exist_ok=True)
    if backup_dir.is_symlink():
        raise BackupError('Backup directory must not be a symlink.')
    try:
        os.chmod(backup_dir, 0o700)
    except OSError:
        pass

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    final_path = backup_dir / f'{_BACKUP_PREFIX}{timestamp}{_BACKUP_SUFFIX}'
    manifest_path = final_path.with_suffix(final_path.suffix + '.sha256.json')

    with tempfile.NamedTemporaryFile(
        dir=backup_dir,
        prefix='tmp_pg_backup_',
        suffix=_BACKUP_SUFFIX,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            'pg_dump',
            '--format=custom',
            '--no-owner',
            '--no-acl',
            f'--host={db_host}',
            f'--port={db_port}',
            f'--username={db_user}',
            f'--file={tmp_path}',
            db_name,
        ]
        proc = subprocess.run(
            cmd,
            env=_pg_env(db_password, db_sslmode),
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        if proc.returncode != 0:
            raise BackupError('pg_dump failed while creating PostgreSQL backup.')

        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass

        info = verify_backup_integrity(tmp_path)
        tmp_path.replace(final_path)
        manifest_payload = {
            'filename': final_path.name,
            'created_at': datetime.now(timezone.utc).isoformat(),
            'database': db_name,
            'sha256': info['sha256'],
            'size_bytes': info['size_bytes'],
            'format': 'pg_dump_custom',
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding='utf-8')
        try:
            os.chmod(manifest_path, 0o600)
        except OSError:
            pass
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    pruned_count = prune_old_backups(backup_dir, retention_days=retention_days)
    return {
        'backup_file': str(final_path),
        'manifest_file': str(manifest_path),
        'sha256': info['sha256'],
        'size_bytes': info['size_bytes'],
        'pruned_count': pruned_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Create a verified HealthIQ PostgreSQL backup.')
    parser.add_argument(
        '--backup-dir',
        default=os.environ.get('HEALTHIQ_BACKUP_DIR', '/var/backups/healthiq/postgres'),
        help='Private directory to store backups.',
    )
    parser.add_argument(
        '--retention-days',
        type=int,
        default=int(os.environ.get('HEALTHIQ_BACKUP_RETENTION_DAYS', '14')),
        help='Number of days to retain backups (0 disables pruning).',
    )
    args = parser.parse_args(argv)

    try:
        result = create_postgres_backup(
            backup_dir=Path(args.backup_dir),
            retention_days=args.retention_days,
            db_name=os.environ.get('DJANGO_DB_NAME', '').strip(),
            db_user=os.environ.get('DJANGO_DB_USER', '').strip(),
            db_password=os.environ.get('DJANGO_DB_PASSWORD', ''),
            db_host=os.environ.get('DJANGO_DB_HOST', '').strip(),
            db_port=os.environ.get('DJANGO_DB_PORT', '5432').strip(),
            db_sslmode=os.environ.get('DJANGO_DB_SSLMODE', 'require').strip(),
        )
    except BackupError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1

    print(
        f"Backup verified: {result['backup_file']} "
        f"({result['size_bytes']} bytes, pruned={result['pruned_count']})"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
