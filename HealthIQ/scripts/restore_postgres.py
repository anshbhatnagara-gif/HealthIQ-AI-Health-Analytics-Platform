#!/usr/bin/env python3
"""Controlled PostgreSQL restore utility for HealthIQ (no Docker required).

Validates backup file integrity (non-symlink regular file, SHA-256 manifest,
and `pg_restore --list`) and requires explicit `--confirm-target <db_name>`
confirmation before running `pg_restore`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

try:
    from backup_postgres import (
        BackupError,
        _pg_env,
        _validate_db_settings,
        verify_backup_integrity,
    )
except ImportError:
    from scripts.backup_postgres import (
        BackupError,
        _pg_env,
        _validate_db_settings,
        verify_backup_integrity,
    )


def restore_postgres_backup(
    *,
    backup_file: Path,
    target_db: str,
    confirm_target: str,
    db_user: str,
    db_password: str,
    db_host: str,
    db_port: str = '5432',
    db_sslmode: str = 'require',
    clean: bool = False,
    dry_run: bool = False,
) -> dict:
    """Validate and optionally restore a verified PostgreSQL custom-format backup."""
    _validate_db_settings(
        name=target_db,
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port,
    )
    if confirm_target != target_db:
        raise BackupError(
            'Explicit confirmation mismatch: --confirm-target must exactly match DJANGO_DB_NAME.'
        )

    info = verify_backup_integrity(backup_file)
    if dry_run:
        return {
            'status': 'validated',
            'restored': False,
            'target_db': target_db,
            'sha256': info['sha256'],
            'size_bytes': info['size_bytes'],
        }

    cmd = [
        'pg_restore',
        '--no-owner',
        '--no-acl',
        '--exit-on-error',
        f'--host={db_host}',
        f'--port={db_port}',
        f'--username={db_user}',
        f'--dbname={target_db}',
    ]
    if clean:
        cmd.extend(['--clean', '--if-exists'])
    cmd.append(str(backup_file))

    proc = subprocess.run(
        cmd,
        env=_pg_env(db_password, db_sslmode),
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if proc.returncode != 0:
        raise BackupError('pg_restore failed while restoring PostgreSQL backup.')

    return {
        'status': 'restored',
        'restored': True,
        'target_db': target_db,
        'sha256': info['sha256'],
        'size_bytes': info['size_bytes'],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Restore a verified HealthIQ PostgreSQL backup.')
    parser.add_argument('backup_file', help='Path to the .dump backup file.')
    parser.add_argument(
        '--confirm-target',
        required=True,
        help='Must exactly match DJANGO_DB_NAME to confirm the restore target.',
    )
    parser.add_argument(
        '--clean',
        action='store_true',
        help='Drop existing objects before recreating (pg_restore --clean --if-exists).',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate backup integrity and confirmation without modifying the database.',
    )
    args = parser.parse_args(argv)

    try:
        result = restore_postgres_backup(
            backup_file=Path(args.backup_file),
            target_db=os.environ.get('DJANGO_DB_NAME', '').strip(),
            confirm_target=args.confirm_target.strip(),
            db_user=os.environ.get('DJANGO_DB_USER', '').strip(),
            db_password=os.environ.get('DJANGO_DB_PASSWORD', ''),
            db_host=os.environ.get('DJANGO_DB_HOST', '').strip(),
            db_port=os.environ.get('DJANGO_DB_PORT', '5432').strip(),
            db_sslmode=os.environ.get('DJANGO_DB_SSLMODE', 'require').strip(),
            clean=args.clean,
            dry_run=args.dry_run,
        )
    except BackupError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1

    print(
        f"Restore {result['status']}: target={result['target_db']} "
        f"({result['size_bytes']} bytes, sha256={result['sha256'][:12]}...)"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
