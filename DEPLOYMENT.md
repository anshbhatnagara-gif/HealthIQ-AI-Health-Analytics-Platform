# HealthIQ Production Deployment Guide (Traditional Linux VPS — No Docker)

This guide describes a provider-neutral Linux VPS deployment using
**PostgreSQL**, **Gunicorn**, **WhiteNoise**, **Nginx**, and **systemd**.
HealthIQ is **not** deployed to a live service by this repository workflow, and
no Docker / Kubernetes configuration is used.

---

## 1. Required Production Configuration

Set environment variables via `/etc/healthiq/healthiq.env` (owned by
`root:healthiq`, mode `0640`) or a secret manager. Use `.env.example` as a
variable-name reference only; never commit real secrets.

Key production variables:
- `DJANGO_ENV=production` (`DEBUG` defaults off and `DJANGO_DEBUG=true` is rejected)
- `DJANGO_SECRET_KEY` (random, ≥ 50 chars, high character variety)
- `DJANGO_ALLOWED_HOSTS` (explicit comma-separated hostnames; `*` is rejected)
- `DJANGO_CSRF_TRUSTED_ORIGINS` (HTTPS origins only)
- `DJANGO_DB_ENGINE=postgresql` with `DJANGO_DB_NAME`, `DJANGO_DB_USER`,
  `DJANGO_DB_PASSWORD`, `DJANGO_DB_HOST`, `DJANGO_DB_PORT=5432`,
  `DJANGO_DB_SSLMODE=require` (or `verify-full`), `DJANGO_DB_CONN_MAX_AGE=60`
- `DJANGO_EMAIL_BACKEND=django.core.mail.backends.smtp.EmailBackend`,
  `DJANGO_EMAIL_HOST`, `DJANGO_EMAIL_PORT=587`, `DJANGO_EMAIL_USE_TLS=true`,
  `DJANGO_DEFAULT_FROM_EMAIL`, `DJANGO_EMAIL_HOST_USER`, `DJANGO_EMAIL_HOST_PASSWORD`
- `DJANGO_PRIVATE_REPORTS_ROOT=/var/lib/healthiq/private_report_uploads`
- `DJANGO_ML_MODELS_ROOT=/var/lib/healthiq/private_ml_models`
- `DJANGO_STATIC_ROOT=/var/www/healthiq/staticfiles`
- `DJANGO_LOG_FORMAT=json` and `DJANGO_LOG_LEVEL=INFO`
- `DJANGO_REPORT_RETENTION_DAYS=0` (or positive integer to enable manual purge)

Local development continues to default to SQLite (`DJANGO_DB_ENGINE=sqlite`).

---

## 2. Database & Migration Preparation

Before running migrations in production:
1. Stop application writes or schedule a maintenance window.
2. Back up PostgreSQL (using `HealthIQ/scripts/backup_postgres.py`) and private storage.
3. Verify the backup with `HealthIQ/scripts/restore_postgres.py --dry-run`.
4. Run `python manage.py check --deploy`.
5. Run `python manage.py makemigrations --check --dry-run`.
6. Review `python manage.py showmigrations`.
7. Run `python manage.py migrate` during the controlled maintenance window.
8. Verify `/healthz/`.

---

## 3. Static Assets (WhiteNoise + Nginx)

Production uses `whitenoise.middleware.WhiteNoiseMiddleware` with
`CompressedManifestStaticFilesStorage` (gzip/brotli compression and hashed
filenames). Run:

```bash
python manage.py collectstatic --noinput
```

`DJANGO_STATIC_ROOT` must never overlap `static/`, `MEDIA_ROOT`,
`PRIVATE_REPORTS_ROOT`, or `ML_MODELS_ROOT`. Serve `/static/` via Nginx (see
`deploy/nginx/healthiq.conf`).

---

## 4. Gunicorn, systemd & Nginx

Reference templates live under `deploy/`:
- `deploy/gunicorn.conf.py` — WSGI server config (Unix socket, timeouts, PHI-safe access log format)
- `deploy/systemd/healthiq-gunicorn.service` — hardened systemd service unit
- `deploy/systemd/healthiq-backup.service` & `deploy/systemd/healthiq-backup.timer` — daily backup timer
- `deploy/nginx/healthiq.conf` — HTTPS termination, `client_max_body_size 105M`, static alias, explicit deny on private storage paths, and `X-Forwarded-Proto` override

Only set `DJANGO_TRUST_PROXY_SSL_HEADER=true` when Nginx overwrites any
client-supplied `X-Forwarded-Proto` and direct access to Gunicorn is blocked.

---

## 5. Health Monitoring & Logging

- `GET /healthz/` probes database connectivity (`SELECT 1`) and essential private
  storage roots (`PRIVATE_REPORTS_ROOT`, `ML_MODELS_ROOT`). Returns HTTP `200`
  `{"status": "ok"}` or HTTP `503` `{"status": "degraded"}` with `Cache-Control: no-store`.
  No internal paths, credentials, user data, or exception text are returned.
- Logs emit to stdout/stderr for `journald` / log shippers. Set
  `DJANGO_LOG_FORMAT=json` for structured JSON logs. `RedactingFilter` scrubs
  passwords, bearer tokens, secret keys, and database URL passwords.

---

## 6. PostgreSQL Backup & Restore

**Backup (`HealthIQ/scripts/backup_postgres.py`):**
```bash
python HealthIQ/scripts/backup_postgres.py \
  --backup-dir /var/backups/healthiq/postgres \
  --retention-days 14
```
Creates a timestamped custom-format `pg_dump` file (`0600` permissions), writes
a `.sha256.json` manifest, validates integrity via SHA-256 and `pg_restore --list`,
and prunes expired backups. Also back up:
- `/var/lib/healthiq/private_report_uploads/`
- `/var/lib/healthiq/private_ml_models/`
- `/var/lib/healthiq/media/profile_photos/`

**Restore (`HealthIQ/scripts/restore_postgres.py`):**
```bash
# Always dry-run first:
python HealthIQ/scripts/restore_postgres.py \
  /var/backups/healthiq/postgres/healthiq_pg_YYYYMMDDTHHMMSSZ.dump \
  --confirm-target healthiq_prod --dry-run

# Actual restore (explicit confirmation required):
python HealthIQ/scripts/restore_postgres.py \
  /var/backups/healthiq/postgres/healthiq_pg_YYYYMMDDTHHMMSSZ.dump \
  --confirm-target healthiq_prod --clean
```

---

## 7. CI/CD & Troubleshooting

- `.github/workflows/ci.yml` runs on pushes and pull requests to `main`:
  installs dependencies, executes `manage.py check`, `makemigrations --check --dry-run`,
  synthetic `check --deploy`, `compileall`, `git diff --check`, and the complete
  Django test suite.
- If static assets fail with missing manifest entries in production, re-run
  `collectstatic --noinput` before restarting Gunicorn.
- If `/healthz/` returns `503`, inspect `journalctl -u healthiq-gunicorn` for
  generic database or storage probe warnings.
- Remember: **these deployment instructions and VPS configs have not been
  executed against a live server by this repository workflow.**
- **Synchronous OCR & ML Recommendation:** Report OCR (`RapidOCR`) and ML model
  training (`scikit-learn`) currently run synchronously inside Gunicorn request
  workers (bounded by page/size limits, `n_jobs=1`, and soft timeouts). For
  higher concurrency on a production VPS, offload long OCR/training jobs to an
  asynchronous worker queue (planned for Phase 14+) and size `GUNICORN_TIMEOUT`
  and worker counts conservatively.
