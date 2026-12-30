import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from config.logging_filters import JsonLogFormatter, RedactingFilter, redact_sensitive_text
from config.settings import _load_environment_settings
from scripts import backup_postgres, restore_postgres


def _base_prod_env(**overrides):
    env = {
        'DJANGO_ENV': 'production',
        'DJANGO_SECRET_KEY': 'SyntheticOnly_Phase12SecretKey_9876543210_ABCDEF_!@#$%',
        'DJANGO_ALLOWED_HOSTS': 'healthiq.example.test',
        'DJANGO_CSRF_TRUSTED_ORIGINS': 'https://healthiq.example.test',
        'DJANGO_EMAIL_BACKEND': 'django.core.mail.backends.smtp.EmailBackend',
        'DJANGO_EMAIL_HOST': 'smtp.example.test',
        'DJANGO_DEFAULT_FROM_EMAIL': 'noreply@healthiq.example.test',
    }
    env.update(overrides)
    return env


class Phase12PostgresAndLoggingSettingsTests(SimpleTestCase):
    def test_sqlite_remains_default_in_development(self):
        cfg = _load_environment_settings({'DJANGO_SECRET_KEY': 'dev-only-synthetic-key'})
        self.assertEqual(cfg['database']['ENGINE'], 'django.db.backends.sqlite3')

    def test_postgresql_production_configuration_is_parsed(self):
        cfg = _load_environment_settings(
            _base_prod_env(
                DJANGO_DB_ENGINE='postgresql',
                DJANGO_DB_NAME='healthiq_prod',
                DJANGO_DB_USER='healthiq_app',
                DJANGO_DB_PASSWORD='synthetic-db-password-value',
                DJANGO_DB_HOST='127.0.0.1',
                DJANGO_DB_PORT='5432',
                DJANGO_DB_SSLMODE='verify-full',
                DJANGO_DB_CONN_MAX_AGE='120',
                DJANGO_LOG_FORMAT='json',
                DJANGO_LOG_LEVEL='WARNING',
            )
        )
        db = cfg['database']
        self.assertEqual(db['ENGINE'], 'django.db.backends.postgresql')
        self.assertEqual(db['NAME'], 'healthiq_prod')
        self.assertEqual(db['USER'], 'healthiq_app')
        self.assertEqual(db['HOST'], '127.0.0.1')
        self.assertEqual(db['PORT'], '5432')
        self.assertEqual(db['CONN_MAX_AGE'], 120)
        self.assertTrue(db['CONN_HEALTH_CHECKS'])
        self.assertEqual(db['OPTIONS']['sslmode'], 'verify-full')
        self.assertEqual(cfg['log_format'], 'json')
        self.assertEqual(cfg['log_level'], 'WARNING')

    def test_postgresql_fails_safely_on_missing_or_invalid_settings(self):
        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(_base_prod_env(DJANGO_DB_ENGINE='mysql'))

        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(
                _base_prod_env(
                    DJANGO_DB_ENGINE='postgresql',
                    DJANGO_DB_NAME='healthiq',
                )
            )

        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(
                _base_prod_env(
                    DJANGO_DB_ENGINE='postgresql',
                    DJANGO_DB_NAME='healthiq',
                    DJANGO_DB_USER='app',
                    DJANGO_DB_PASSWORD='pw',
                    DJANGO_DB_HOST='127.0.0.1',
                    DJANGO_DB_PORT='99999',
                )
            )

        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(
                _base_prod_env(
                    DJANGO_DB_ENGINE='postgresql',
                    DJANGO_DB_NAME='healthiq',
                    DJANGO_DB_USER='app',
                    DJANGO_DB_PASSWORD='pw',
                    DJANGO_DB_HOST='127.0.0.1',
                    DJANGO_DB_SSLMODE='disable',
                )
            )

        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(
                _base_prod_env(
                    DJANGO_DB_ENGINE='postgresql',
                    DJANGO_DB_NAME='healthiq',
                    DJANGO_DB_USER='app',
                    DJANGO_DB_PASSWORD='pw',
                    DJANGO_DB_HOST='127.0.0.1',
                    DJANGO_DB_CONN_MAX_AGE='-5',
                )
            )

    def test_log_format_and_level_validation(self):
        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(_base_prod_env(DJANGO_LOG_FORMAT='xml'))
        with self.assertRaises(ImproperlyConfigured):
            _load_environment_settings(_base_prod_env(DJANGO_LOG_LEVEL='VERBOSE'))

    def test_whitenoise_cookies_and_private_storage_separation(self):
        self.assertIn('whitenoise.middleware.WhiteNoiseMiddleware', settings.MIDDLEWARE)
        sec_idx = settings.MIDDLEWARE.index('django.middleware.security.SecurityMiddleware')
        wn_idx = settings.MIDDLEWARE.index('whitenoise.middleware.WhiteNoiseMiddleware')
        self.assertEqual(wn_idx, sec_idx + 1)
        self.assertIn('whitenoise', settings.STORAGES['staticfiles']['BACKEND'])
        self.assertTrue(settings.SESSION_COOKIE_HTTPONLY)
        self.assertEqual(settings.SESSION_COOKIE_SAMESITE, 'Lax')
        self.assertEqual(settings.CSRF_COOKIE_SAMESITE, 'Lax')
        self.assertNotEqual(
            Path(settings.PRIVATE_REPORTS_ROOT).resolve(),
            Path(settings.STATIC_ROOT).resolve(),
        )
        self.assertNotEqual(
            Path(settings.ML_MODELS_ROOT).resolve(),
            Path(settings.STATIC_ROOT).resolve(),
        )

    def test_extended_redaction_and_json_log_formatter(self):
        sample = (
            'DJANGO_DB_PASSWORD=supersecret PGPASSWORD=pgsec '
            'Authorization: Bearer abc.def.ghi '
            'postgres://healthiq:urlpass@db.example.test:5432/healthiq'
        )
        cleaned = redact_sensitive_text(sample)
        for leak in ('supersecret', 'pgsec', 'abc.def.ghi', 'urlpass'):
            self.assertNotIn(leak, cleaned)
        self.assertIn('[REDACTED]', cleaned)

        rec = logging.LogRecord('HealthIQ.ops', logging.INFO, __file__, 10, sample, (), None)
        RedactingFilter().filter(rec)
        json_line = JsonLogFormatter().format(rec)
        parsed = json.loads(json_line)
        self.assertEqual(parsed['level'], 'INFO')
        self.assertEqual(parsed['logger'], 'HealthIQ.ops')
        self.assertNotIn('urlpass', parsed['message'])
        self.assertNotIn('supersecret', parsed['message'])


class Phase12HealthCheckTests(TestCase):
    def test_health_check_degrades_safely_when_storage_root_is_invalid(self):
        with TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / 'not-a-directory'
            bad_file.write_text('x', encoding='utf-8')
            with override_settings(PRIVATE_REPORTS_ROOT=bad_file):
                resp = self.client.get(reverse('health-check'))
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json(), {'status': 'degraded'})
        self.assertIn('no-store', resp['Cache-Control'])
        self.assertNotIn('not-a-directory', resp.content.decode())


class Phase12BackupRestoreAndDeployArtifactsTests(SimpleTestCase):
    def test_postgres_backup_verify_prune_and_restore_with_mocked_binaries(self):
        with TemporaryDirectory() as tmp:
            backup_dir = Path(tmp) / 'pg_backups'

            def _fake_subprocess(cmd, **kwargs):
                if cmd[0] == 'pg_dump':
                    for arg in cmd:
                        if arg.startswith('--file='):
                            Path(arg.split('=', 1)[1]).write_bytes(b'PGDMP-synthetic-backup-bytes')
                    return SimpleNamespace(returncode=0, stdout='', stderr='')
                if cmd[0] == 'pg_restore':
                    return SimpleNamespace(returncode=0, stdout='TOC OK', stderr='')
                raise AssertionError(f'Unexpected command: {cmd}')

            with patch('scripts.backup_postgres.subprocess.run', side_effect=_fake_subprocess):
                backup_result = backup_postgres.create_postgres_backup(
                    backup_dir=backup_dir,
                    retention_days=7,
                    db_name='healthiq_test',
                    db_user='healthiq_app',
                    db_password='synthetic-password',
                    db_host='127.0.0.1',
                )

            dump_path = Path(backup_result['backup_file'])
            manifest_path = Path(backup_result['manifest_file'])
            self.assertTrue(dump_path.exists())
            self.assertTrue(manifest_path.exists())
            self.assertEqual(backup_result['pruned_count'], 0)

            # Create an old synthetic backup and ensure retention pruning removes it.
            stale_dump = backup_dir / 'healthiq_pg_20200101T000000Z.dump'
            stale_dump.write_bytes(b'old-backup')
            stale_time = 1577836800  # 2020-01-01T00:00:00Z
            os.utime(stale_dump, (stale_time, stale_time))
            self.assertEqual(backup_postgres.prune_old_backups(backup_dir, retention_days=7), 1)
            self.assertFalse(stale_dump.exists())

            # Restore requires explicit matching target confirmation.
            with self.assertRaises(backup_postgres.BackupError):
                restore_postgres.restore_postgres_backup(
                    backup_file=dump_path,
                    target_db='healthiq_test',
                    confirm_target='wrong_db',
                    db_user='healthiq_app',
                    db_password='synthetic-password',
                    db_host='127.0.0.1',
                )

            # Dry-run validates integrity without executing restore.
            with patch('scripts.backup_postgres.subprocess.run', side_effect=_fake_subprocess):
                dry = restore_postgres.restore_postgres_backup(
                    backup_file=dump_path,
                    target_db='healthiq_test',
                    confirm_target='healthiq_test',
                    db_user='healthiq_app',
                    db_password='synthetic-password',
                    db_host='127.0.0.1',
                    dry_run=True,
                )
            self.assertEqual(dry['status'], 'validated')
            self.assertFalse(dry['restored'])

            # Real restore invokes pg_restore when confirmed and verified.
            with (
                patch('scripts.backup_postgres.subprocess.run', side_effect=_fake_subprocess),
                patch('scripts.restore_postgres.subprocess.run', side_effect=_fake_subprocess),
            ):
                restored = restore_postgres.restore_postgres_backup(
                    backup_file=dump_path,
                    target_db='healthiq_test',
                    confirm_target='healthiq_test',
                    db_user='healthiq_app',
                    db_password='synthetic-password',
                    db_host='127.0.0.1',
                    clean=True,
                )
            self.assertEqual(restored['status'], 'restored')
            self.assertTrue(restored['restored'])

            # Tampered backup fails SHA-256 integrity verification before pg_restore runs.
            dump_path.write_bytes(b'TAMPERED-CONTENT')
            with self.assertRaises(backup_postgres.BackupError):
                backup_postgres.verify_backup_integrity(dump_path)

    def test_deploy_and_ci_files_exist_and_avoid_docker(self):
        repo_root = Path(settings.BASE_DIR).parent
        expected_files = (
            repo_root / 'deploy' / 'gunicorn.conf.py',
            repo_root / 'deploy' / 'nginx' / 'healthiq.conf',
            repo_root / 'deploy' / 'systemd' / 'healthiq-gunicorn.service',
            repo_root / 'deploy' / 'systemd' / 'healthiq-backup.service',
            repo_root / 'deploy' / 'systemd' / 'healthiq-backup.timer',
            repo_root / '.github' / 'workflows' / 'ci.yml',
        )
        for path in expected_files:
            with self.subTest(path=str(path)):
                self.assertTrue(path.is_file())
                content = path.read_text(encoding='utf-8')
                self.assertNotIn('docker-compose', content.lower())
                self.assertNotIn('kubernetes', content.lower())

        ci_yaml = yaml.safe_load((repo_root / '.github' / 'workflows' / 'ci.yml').read_text(encoding='utf-8'))
        self.assertIn('jobs', ci_yaml)
        self.assertIn('checks-and-tests', ci_yaml['jobs'])
