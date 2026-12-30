# HealthIQ — Security & Privacy Policy

HealthIQ processes sensitive personal health measurements and medical reports. This document summarizes the implemented security controls, privacy guarantees, and known limitations.

---

## 1. Private Report Storage

- Uploaded medical reports are stored using `PrivateReportStorage` (`report_analyzer/storage.py`) at `HealthIQ/private_report_uploads/`, which is **outside** `MEDIA_ROOT` and excluded by `.gitignore`.
- Files are placed under `<sha256(user_id)>/<uuid4().hex>.<canonical_ext>`, where `<canonical_ext>` is determined solely by the validated file format — never from the user-supplied filename extension.
- `PrivateReportStorage` sets `file_permissions_mode=0o600` and `directory_permissions_mode=0o700` (POSIX; Windows relies on OS user ACLs).
- `PrivateReportStorage.url()` raises `ValueError` so private files can never be exposed as public URLs.
- Original filenames are sanitized (`sanitize_original_filename`) by stripping path segments, calling Django's `get_valid_filename`, verifying allowed extensions, and capping length at 255 characters.

---

## 2. Authentication, Authorization & Owner Isolation

- Custom email-based `User` model (`accounts.User`) with Django's standard `AUTH_PASSWORD_VALIDATORS` and mandatory email verification (`ACCOUNT_EMAIL_VERIFICATION = 'mandatory'`).
- `ACCOUNT_PREVENT_ENUMERATION = True` reduces account discovery risk during signup/reset flows.
- Every health profile, health record, and health report view enforces `@login_required`.
- All object lookups scope strictly to the authenticated owner (e.g., `get_object_or_404(HealthReport, pk=pk, user=request.user)`), returning `404` for cross-user access attempts.
- State-changing endpoints enforce CSRF protection and explicit HTTP method decorators:
  - `report_delete`: `@require_POST` + CSRF; deletes the private file before removing the DB row (preserving the DB record on `OSError`).
  - `report_review` & `report_review_results`: `@require_POST` + CSRF + owner scoping.
  - `report_download`: `@require_GET` + owner scoping; returns `FileResponse` with `as_attachment=True`, sanitized filename, server-validated MIME type (`MIME_TYPES_BY_FORMAT`), and `X-Content-Type-Options: nosniff`.
  - `logout_view`: `@require_POST`.

---

## 3. File Upload Validation & Resource Limits

Extensions and client-supplied MIME types are **never** trusted alone:

- **Streaming Size Validation:** Uploads are validated by actual streamed byte count (not only `uploaded_file.size`), using `TemporaryDirectory` cleanup on completion.
- **Magic-Byte & Structural Inspection (`validation.py`):**
  - **PDF:** `%PDF-` signature within first 1024 bytes, PyMuPDF structural open (`mmap` read-only), rejects encrypted PDFs (`needs_pass`), 0-page PDFs, > 500 pages, > 100 MB, > 25 OCR pages, and > 200 DPI rendered size.
  - **Images (`JPG`/`JPEG`/`PNG`/`WEBP`):** Magic-byte match + Pillow `verify()` + full `load()`, `Image.MAX_IMAGE_PIXELS` + `DecompressionBombWarning` promoted to error, 16–8000 px per side, 40 MP cap, ≤ 20 MB, animated/multi-frame WEBP rejected.
  - **OOXML (`DOCX`/`XLSX`):** ZIP magic + safe entry inspection rejecting encrypted archives, > 1,000 entries, > 50 MB uncompressed total, compression ratio > 100, macro markers (`vbaProject.bin`, `macroEnabled`), and legacy OLE2 (`.doc`, `.xls`). Every `.xml` and `.rels` member is parsed with `defusedxml` (≤ 20 MB per XML entry) to block XXE and XML entity expansion attacks.
  - **XLSX Execution Safety:** Opened with `read_only=True, data_only=True` — **never** evaluates formulas; capped at 20 sheets, 10,000 rows/sheet, 100 columns/row, and 100,000 total cells.
  - **DOCX Limits:** Capped at 50,000 paragraphs and 1,000 tables.
- **Non-Truncating Text Cap:** Extracted and reviewed text exceeding `5,000,000` characters is rejected outright rather than silently truncated.
- **No Code Execution:** Uploaded files, macros, scripts, and formulas are never executed.

---

## 4. Privacy Safeguards & Local-Only Processing

- **No External AI / OCR APIs:** OCR runs locally via RapidOCR + ONNX Runtime using bundled `.onnx` models; explanations run locally via curated Python dictionaries and regex rules. Medical documents never leave the server.
- **Safe Error Messages:** Unexpected parser exceptions are wrapped in generic `PdfProcessingError` / `ReportProcessingError` messages without leaking filesystem paths, stack traces, or medical content.
- **No Sensitive Metadata in Explanations:** Phase 6.2 excludes `notes`, `user_id`, and `record.pk`; Phase 6.3 matches only curated clinical terms and excerpts without echoing unrelated patient identifiers or prompt-injection text.
- **Traceability:** Original `raw_ocr_text` and `extracted_text` are preserved separately from user-corrected `reviewed_text`.
- **No Medical Claims:** High OCR confidence does not imply medical verification. Educational disclaimers appear on all explanation views.

---

## 5. Secret & Configuration Management

- `DJANGO_SECRET_KEY` is required via environment variable. In production, `DJANGO_ENV=production` defaults `DEBUG` to false, rejects `DJANGO_DEBUG=true`, and requires a randomly generated key of at least 50 characters.
- Production requires explicit `DJANGO_ALLOWED_HOSTS` values (wildcard `*` is rejected). `DJANGO_SESSION_COOKIE_SECURE` and `DJANGO_CSRF_COOKIE_SECURE` default to true and cannot be disabled in production.
- `DJANGO_CSRF_TRUSTED_ORIGINS` accepts comma-separated origins and requires HTTPS origins in production.
- `DJANGO_SECURE_SSL_REDIRECT` defaults off in development and on in production. HSTS defaults to zero seconds and is enabled only when explicitly configured; preload requires one year and subdomain coverage.
- `DJANGO_SECURE_CONTENT_TYPE_NOSNIFF`, `DJANGO_SECURE_REFERRER_POLICY`, and `DJANGO_X_FRAME_OPTIONS` configure additional response protections. Production cannot disable content-type nosniff.
- Django's built-in Content Security Policy middleware limits scripts, forms, connections, and most resources to the same origin; data/blob image and font sources are also allowed for generated content. Plugins and frames are denied. Executable scripts must be served from the application origin. The dashboard's Plotly.js bundle is served from the installed Python `plotly` package, not a CDN. Plotly creates inline chart styles, so `style-src` includes `'unsafe-inline'`; this does not permit inline JavaScript.
- `DJANGO_STATIC_ROOT` defaults to `HealthIQ/staticfiles/`, separate from `HealthIQ/static/` and `MEDIA_ROOT`. `collectstatic` is a deployment operation; uploaded reports remain in private storage outside `MEDIA_ROOT`.
- `DJANGO_TRUST_PROXY_SSL_HEADER` defaults off. Set it to `true` only in production behind a trusted TLS-terminating proxy that strips client-supplied `X-Forwarded-Proto`, sets the header itself, and prevents direct untrusted access to Django. Otherwise leave it unset; trusting a spoofable proxy header can make Django treat an insecure request as HTTPS.
- `DJANGO_EMAIL_BACKEND` configures Django's default mailer; local development defaults to the console backend. Production rejects the console backend and requires `DJANGO_DEFAULT_FROM_EMAIL`. SMTP options are read from `DJANGO_EMAIL_*` variables.
- `.gitignore` excludes `.env`, `.env.*`, `*.sqlite3`, `*.sqlite3-journal`, `HealthIQ/private_report_uploads/`, `HealthIQ/private_ml_models/`, `media/`, `uploads/`, and `venv/`.
- `.env.example` contains placeholder variable names only — never real keys or credentials.

---

## 6. Data Export, Account Deletion & Retention

- The authenticated Account settings export returns a versioned JSON attachment generated in memory with `Cache-Control: no-store`. It includes account/profile fields, the user's health profile and records, and report metadata such as original filename and status. It excludes credentials/password hashes/tokens, profile-photo bytes, report files, OCR/extracted/reviewed text, and structured OCR result rows. Exported filenames and health records are still sensitive and must be protected by the user.
- Account deletion requires the signed-in user, a CSRF-protected POST, and the exact confirmation phrase `DELETE`. GET requests only display the confirmation page. The operation removes the user's database rows via the account cascade and attempts to remove that user's report files and profile photo after validating each path.
- Filesystem changes cannot participate in the database transaction. If a later file deletion fails, database deletion rolls back and the account remains, but earlier files removed during that attempt cannot be restored. The application reports failure without exposing filesystem paths. This process is not a guarantee of secure erasure; backups, snapshots, and storage media may retain copies.
- Report retention is disabled by default (`DJANGO_REPORT_RETENTION_DAYS=0`). A positive value enables age-based eligibility; `PROCESSING` reports are excluded. The `purge_expired_reports --dry-run` command validates candidates without deletion. Actual cleanup requires `--confirm` and `DJANGO_ENV=production`; it is never scheduled automatically. Out-of-root/unsafe paths and filesystem errors are preserved and counted; missing files can have their expired metadata removed.
- Retention and deletion operate only on `HealthReport` rows and files owned by the authenticated user (account deletion) or globally eligible rows (explicit maintenance command). Operators must secure database backups and private storage, control access to production command execution, and establish their own backup lifecycle.
- Report provenance and extraction metadata are stored only inside the owner's `HealthReport.structured_results` JSON and are never served without owner-scoped report authorization. PDF pages, image identifiers, DOCX locations and XLSX cells are metadata derived locally; unavailable provenance is never guessed.
- Extracted confidence labels are not medical certainty. Numeric validation rejects non-finite or implausibly large values and the review form records invalid dates as review warnings rather than silently converting them.
- Duplicate and conflict warnings preserve every original row. Unit or date mismatches prevent merging, and manual corrections do not replace the original extracted value/unit fields.
- Analytics data is derived directly from owner-scoped database queries and is not cached. This avoids cross-user cache leakage and stale private analytics after record changes.
- Production logging uses separate development/production levels and a message filter that redacts common password, secret, token, authorization and credential labels. Health records and report/OCR text must not be written to application logs.
- The `/healthz/` endpoint performs a minimal database read and returns only `ok` or `degraded`. It does not expose credentials, paths, exception text or user data.
- Custom 400/403/404/500 templates provide generic responses. Production 500 responses must not include stack traces or internal paths.
- Report review provenance is owner-scoped and rendered from stored metadata only. DOCX paragraph/table/row/column and XLSX worksheet/cell/row references are supplied by local parsing; PDF and image locations use page/source identifiers. Unavailable locations are shown explicitly. Private file paths and report contents are not returned as source-location strings.

## 7. Local Machine Learning Security & Privacy

- **Owner Isolation & Zero Cross-User Mixing:** Every dataset preparation, training, lifecycle action (rollback, retire, version listing), prediction, evaluation, and anomaly monitoring call enforces `@login_required` / `is_authenticated`, filters `HealthRecord` strictly by `user=request.user`, and stores artifacts and anomaly history under `HealthIQ/private_ml_models/<sha256(user_id)>/`.
- **No Sensitive Features or Raw Data in Artifacts:** `notes`, `email`, `full_name`, and raw health record series are never passed into ML features, `metadata.json`, `registry.json`, `anomaly_history.json`, or application logs. `validate_model_metadata()` explicitly rejects forbidden raw-data keys (`raw_records`, `health_records`, `training_rows`, `notes`, `email`, `full_name`, `dataframe`, `observations`).
- **Private Model Storage & Safe Deserialization:** `PrivateModelStorage.url()` raises `ValueError` so model artifacts cannot be exposed via URLs. HealthIQ never accepts or executes uploaded or user-provided model files. Before `joblib.load()` executes on a locally generated artifact, `ml_engine/services/persistence.py` verifies path containment, regular non-symlink file status, size limits (`<= 25 MB` artifacts, `<= 1 MB` metadata/history, `<= 2 MB` registry), `owner_hash`, required metadata schema, feature compatibility, SHA-256 digest, and `salted_hmac` signature, followed by strict `sklearn.pipeline.Pipeline` and estimator class verification.
- **Atomic Persistence, Concurrency & Lifecycle Safety:** Registry updates and anomaly history writes use cross-platform in-process thread locks paired with atomic `O_CREAT | O_EXCL` lockfiles and `fsync` + atomic rename writes. Exclusive per-`(user, metric, algorithm)` training locks guard against duplicate concurrent runs and recover stale locks from interrupted jobs safely. New models are verified on disk before replacing the active version; failed/interrupted training leaves the previously verified model active.
- **CSRF, Parameter Validation & Caching:** `POST /ml/train/`, `POST /ml/models/rollback/`, and `POST /ml/models/retire/` require CSRF and POST; all ML query, version, prediction, and anomaly endpoints validate metric keys, algorithms, version IDs (`^[A-Za-z0-9_-]{8,64}$`), and horizon bounds (`1–14` days) and return `Cache-Control: private, no-store` and `X-Content-Type-Options: nosniff`.
- **Account Deletion Cleanup:** `delete_user_account()` removes the user's `private_ml_models/<sha256(user_id)>` directory cleanly (including artifacts, registry, lockfiles, and anomaly history).
- **Experimental Disclaimer & Limitations:** ML outputs are strictly experimental statistical estimates and outlier indicators; empirical residual intervals are not clinical confidence intervals; and models are never marked clinically validated or production-ready solely from good holdout metrics.

---

## 8. Personalized Insights Security & Privacy

- **Owner Isolation & Authentication:** `/insights/`, `/insights/api/`, and `/insights/<pk>/action/` enforce `@login_required`. All insight generation, correlation analysis, period comparison, and `HealthInsightRecord` queries filter strictly by `user=request.user`; cross-user action attempts return `404`.
- **Minimal Stored Metadata:** `HealthInsightRecord` persists only aggregate statistical evidence, classification labels, explanations, limitations, and timestamps—never raw health record series, `notes`, uploaded reports, or other users' data.
- **No Sensitive Data in Logs & Safe Caching:** Status-change audit logs record only a 12-character SHA-256 owner hash, action name, and insight category. `/insights/`, `/insights/api/`, and `/dashboard/` return `Cache-Control: private, no-store, no-cache, max-age=0, must-revalidate`, `Pragma: no-cache`, `Expires: 0`, and `X-Content-Type-Options: nosniff`.
- **CSRF & Method Safety:** `POST /insights/<pk>/action/` requires CSRF and POST (rejects GET with `405`, missing CSRF with `403`).
- **Local-Only Execution & Non-Diagnostic Boundaries:** All statistical correlations, period comparisons, rankings, and explanations execute locally with zero external AI/LLM/cloud APIs. Outputs are strictly informational statistical observations and are never labeled as medical diagnoses, clinical risk scores, or emergency alerts.
- **Account Deletion Cleanup:** `HealthInsightRecord.user` uses `on_delete=models.CASCADE`, ensuring `delete_user_account()` removes all persisted insight history for the deleted account.

---

## 9. Production Infrastructure Security (Phase 12)

- **Database Security:** PostgreSQL requires explicit credentials via environment variables (`DJANGO_DB_NAME`, `DJANGO_DB_USER`, `DJANGO_DB_PASSWORD`, `DJANGO_DB_HOST`) and rejects `DJANGO_DB_SSLMODE=disable` in production.
- **Cookie & Transport Hardening:** `SESSION_COOKIE_HTTPONLY=True`, `SESSION_COOKIE_SAMESITE='Lax'`, `CSRF_COOKIE_SAMESITE='Lax'`, mandatory secure cookies and HTTPS redirects in production, optional incremental HSTS, and strict `SECURE_CSP`.
- **Log Redaction:** `RedactingFilter` scrubs passwords, bearer tokens, secret keys, `DJANGO_DB_PASSWORD`, `PGPASSWORD`, and embedded database URL passwords in both text and JSON log formats. Gunicorn access logs omit query strings.
- **Backup Security:** `backup_postgres.py` passes passwords only via child process env (`PGPASSWORD`), uses `shell=False`, creates `0600` files inside `0700` directories, verifies SHA-256 + `pg_restore --list`, and `restore_postgres.py` requires exact `--confirm-target` confirmation.
- **Private Storage Isolation:** `DJANGO_PRIVATE_REPORTS_ROOT` and `DJANGO_ML_MODELS_ROOT` allow moving private artifacts outside the app directory on Linux VPS; `config/settings.py` blocks overlaps with `STATIC_ROOT` / `MEDIA_ROOT`, and `deploy/nginx/healthiq.conf` explicitly denies private storage paths and dotfiles.

---

## 10. Known Security & Operational Limitations

- **Profile Photos in `MEDIA_ROOT`:** Unlike medical reports, `User.profile_photo` uses Django's default `MEDIA_ROOT` (served via `static()` when `DEBUG=True`). Do not upload sensitive medical documents as profile photos.
- **Synchronous OCR & ML Worker Bounds:** A hung native ONNX C++ inference call stops waiting at `OcrTimeoutError`, though Python cannot forcibly terminate the underlying worker thread; ML training bounds `n_jobs=1`, `5,000` observations, and a `30s` soft timeout. Async worker isolation is recommended for high-concurrency production.
- **Development Defaults:** `DJANGO_ENV` defaults to `development`, `DEBUG` defaults to `True`, `DATABASES` uses SQLite, and email uses `console.EmailBackend`. Production deployments must set `DJANGO_ENV=production`, explicit `DJANGO_ALLOWED_HOSTS`, a valid secret key, secure HTTPS termination, a real mail backend, and a production WSGI/ASGI server. HSTS should be enabled only after all HTTPS and subdomain behavior is verified.
- **CSP style exception:** Plotly's client-side chart rendering uses inline style attributes; the policy permits inline styles for this reason while keeping executable scripts restricted to same-origin files.
- **No Automatic Malware Scanning:** HealthIQ performs format/structural validation and avoids executing uploaded content, but does not integrate an antivirus engine (e.g., ClamAV).
