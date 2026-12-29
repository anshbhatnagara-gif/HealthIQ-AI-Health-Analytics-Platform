# HealthIQ Production Deployment Guide

This guide describes a provider-neutral Django deployment. HealthIQ is not
deployed to a live service by this repository workflow.

## 1. Required configuration

Set `DJANGO_ENV=production`, `DJANGO_SECRET_KEY`, and explicit
`DJANGO_ALLOWED_HOSTS`. The secret key must be high-entropy and supplied only
by the deployment secret manager. Set HTTPS-trusted origins and the production
SMTP backend. Use `.env.example` as a variable-name reference only; do not
commit real secrets.

Production defaults secure cookies and HTTPS redirects on. HSTS is disabled
until HTTPS and every subdomain are verified. Enable HSTS incrementally with
`DJANGO_SECURE_HSTS_SECONDS`, include-subdomains and preload only after a
stable HTTPS deployment.

## 2. Database and migration preparation

The current SQLite configuration is suitable for local development and small
deployments. Before a production migration:

1. Stop application writes or schedule a maintenance window.
2. Back up the SQLite file and private media/report-storage directory.
3. Restore the backup to a test environment and verify it.
4. Run `python manage.py check --deploy`.
5. Run `python manage.py makemigrations --check --dry-run`.
6. Review `python manage.py showmigrations`.
7. Run `python manage.py migrate` with deployment credentials.
8. Run deployment checks and verify `/healthz/`.

Phase 8.3 adds health-record owner/date and owner/type/date indexes. Existing
database data is not modified or inspected by this repository's test workflow.
The migration must be applied by the deployment operator, never by local tests.

For PostgreSQL or another database, introduce a tested database adapter,
provider-specific connection settings and a staged migration plan. Do not
change database settings without an explicit data migration and backup plan.

## 3. Static assets

Collect static files before starting the application:

```powershell
python manage.py collectstatic --noinput
```

`STATIC_ROOT` must be separate from source static files, `MEDIA_ROOT`, and
private report storage. Serve `/static/` through the reverse proxy or static
file server. Set long-lived immutable caching only for hashed assets, but
verify asset filenames before applying immutable cache rules.

Use the existing same-origin local Plotly bundle and application CSS/JavaScript.
Do not expose `private_report_uploads/` or `MEDIA_ROOT` as public static roots.

## 4. HTTPS and reverse proxy

Terminate HTTPS at the trusted reverse proxy or hosting platform. Forward
requests to WSGI or ASGI:

- WSGI: `config.wsgi:application`
- ASGI: `config.asgi:application`

Use a standard production server such as Gunicorn or an approved ASGI server.
No server package is added by Phase 8.4.

Only enable `DJANGO_TRUST_PROXY_SSL_HEADER=true` if the proxy removes
client-supplied `X-Forwarded-Proto` and sets it itself. Direct Django access
must be blocked. Configure `ALLOWED_HOSTS` and HTTPS `CSRF_TRUSTED_ORIGINS`
explicitly.

## 5. Health monitoring

`GET /healthz/` returns HTTP 200 and `{"status":"ok"}` when the database
responds. It returns HTTP 503 and `{"status":"degraded"}` if the database
read fails. It returns no credentials, paths, user data or exception details.
Configure a load balancer or scheduler to send GET requests only.

The health endpoint is not an application-wide dependency check. Add provider
or storage checks separately if private-file availability is also operationally
required.

## 6. Backup and recovery

Back up:

- The SQLite database or production database.
- `MEDIA_ROOT/profile_photos/` and private report storage.
- Static assets can be regenerated, but retain the release artifact.
- Environment-variable names and secret-manager references; never back up
  plaintext secrets in application source or public storage.

For rollback:

1. Stop writes and preserve a fresh database backup.
2. Restore the previous application release.
3. Restore compatible database migrations only with the documented migration
   backup and rollback procedure.
4. Restore static assets and verify `/healthz/`.
5. Verify authentication, private report access and account export/deletion.

## 7. Deployment checklist

- Confirm `DJANGO_ENV=production` and `DEBUG` is false.
- Confirm an explicit allowed-host and HTTPS trusted-origin configuration.
- Confirm the secret key and SMTP configuration are in the secret manager.
- Confirm secure cookies and proxy settings.
- Confirm HSTS is intentionally enabled only after HTTPS verification.
- Run `collectstatic` and serve only the static root.
- Back up the database and private storage.
- Apply migrations during a controlled maintenance window.
- Start the production server and verify `/healthz/`.
- Verify CSP, secure headers and private owner-scoped routes.
- Monitor safe application logs for 4xx/5xx and security warnings.
