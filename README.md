# HealthIQ — AI Health Analytics Platform

HealthIQ is a privacy-focused Django web application for tracking personal health measurements, visualizing descriptive trends, securely storing multi-format medical reports, extracting lab results with **local, offline OCR**, and viewing **curated, educational** explanations of supported medical terms and values.

> **Educational Disclaimer:** HealthIQ provides descriptive analytics and curated educational explanations only. It is **not** a medical device, does not provide medical advice, and does **not** diagnose, classify, or recommend treatments. Always verify OCR-extracted values against the original report and consult a qualified healthcare professional for clinical interpretation.

---

## Problem Statement

Personal health data is often scattered across manual logs, lab PDFs, smartphone photos of paper reports, Word summaries, and spreadsheets. Cloud-based OCR and third-party LLM services create privacy risks when applied to sensitive medical documents, while raw OCR output often scrambles table reading order or misreads units and digits.

HealthIQ addresses this by combining:
- Owner-scoped personal health tracking and descriptive analytics.
- Private, local storage for multi-format medical reports (`PDF`, `JPG/JPEG`, `PNG`, `WEBP`, `DOCX`, `XLSX`).
- Completely **local, offline OCR** via **RapidOCR + ONNX Runtime** (no Tesseract binary, no cloud OCR, no external AI APIs).
- Spatial table-row reconstruction with explicit **manual review and correction** before explanation.
- Curated, rule-based educational explanations that never invent missing values, units, or reference ranges.

---

## Implemented Features

- **Accounts & Security (`accounts`):** Custom email-based `User` model (`django-allauth`), signup with Terms/Privacy acceptance timestamps, mandatory email verification flow (console backend in development), profile management with validated JPEG/PNG/WebP photo uploads, password change/reset templates, account settings, authenticated JSON data export, and confirmed account/data deletion.
- **Health Profiles (`health_profiles`):** One-to-one user profile capturing date of birth, gender, height, weight, blood group, allergies, medical conditions, medications, and calculated BMI (`bmi` property) / completion flag (`is_complete`).
- **Health Records (`health_records`):** Full CRUD for typed, unit-validated measurements — Blood Pressure (systolic/diastolic `mmHg`), Heart Rate (`BPM`), Blood Glucose (`mg/dL`), and Body Temperature (`°C` / `°F`) — enforced by both `Model.clean()` and database `CheckConstraint`s.
- **Descriptive Analytics Dashboard (`analytics_engine`):** Date-range filtered statistics, period-over-period comparisons, recording cadence (active days, median gap days), first-vs-latest chronological summaries, and interactive Plotly charts rendered client-side.
- **Experimental Local Machine Learning & Monitoring (`ml_engine`):** Owner-isolated, unit-separated local forecasting (`LinearRegression` baseline and `RandomForestRegressor`) and statistical outlier detection (`IsolationForest`) using `scikit-learn`, `pandas`, and `numpy`, with chronological evaluation (MAE, RMSE, R², persistence/mean baseline comparisons, actual-vs-predicted holdout charts), model version history, atomic replacement, concurrent training locks, safe rollback and retirement, freshness/compatibility checks, HMAC-verified private artifact persistence, owner-scoped minimal anomaly history, and Plotly forecast visualizations. All outputs are experimental estimates only and are not clinically validated.
- **Multi-Format Medical Report Analyzer (`report_analyzer`):**
  - Private storage outside `MEDIA_ROOT` (`HealthIQ/private_report_uploads/`) using SHA-256 hashed user directories and UUID filenames with canonical server-assigned extensions.
  - Signature and structural validation for **PDF**, **JPG/JPEG**, **PNG**, **WEBP**, **DOCX**, and **XLSX** (blocking legacy `.doc`/`.xls`, macro-enabled `.docm`/`.xlsm`, animated WEBP, scripts, encrypted files, ZIP bombs, XXE payloads, and image decompression bombs).
  - Native text extraction for PDFs with per-page offline RapidOCR fallback for scanned and hybrid PDFs.
  - Box-aware spatial table-row reconstruction preserving original `raw_ocr_text` and `extracted_text`.
  - Structured extraction of test name, value, unit (including `%` and attached units like `5%`), reference range (including phrase ranges like `Less than 200`), and explicit `H`/`L` flags, flagging uncertain/unrecognized units (never auto-correcting them) for manual review.
  - Owner-scoped editable **Extracted Lab Results** table and raw text review workflow that preserve original OCR output for traceability.
  - Attachment-only downloads with validated MIME type and `X-Content-Type-Options: nosniff`.
  - Optional, manually invoked expired-report cleanup with dry-run support, path validation, and explicit production confirmation.
- **Curated Educational Explanations & Personalized Insights (`ai_engine`):**
  - **Phase 6.1 Glossary:** 14 curated medical terms (including `HbA1C (hemoglobin A1C)` and `Estimated average glucose (eAG)`) with authoritative NIH/MedlinePlus/CDC source links and zero invented numeric reference ranges.
  - **Phase 6.2 Health Value Explanations:** Neutral explanations of `HealthRecord` entries integrated into the record detail page.
  - **Phase 6.3 / 6.4 Report Explanations:** Consumes matched or user-reviewed structured lab rows (or extracted text fallback), surfaces OCR uncertainty warnings, skips automatic explanation of low-confidence/uncertain values, and preserves educational disclaimers and unavailable page-provenance notices.
  - **Phase 11 Personalized Health Insights & Explainable Analytics (`/insights/`):** Local, owner-scoped intelligence layer combining descriptive trends, weekly/monthly/selected-range period comparisons (`analytics_engine/services/period_summary.py`), daily-aggregated Pearson/Spearman metric correlations (`analytics_engine/services/correlations.py`), Phase 9–10 ML predictions, and `IsolationForest` outliers into prioritized, evidence-backed observations with transparent ranking factors, owner-scoped history (`HealthInsightRecord`), filtering, and review/dismiss controls. All insights are informational statistical observations only—never medical advice or diagnosis.

See [FEATURES.md](FEATURES.md) for the complete status breakdown (implemented, partial, deferred, and roadmap).

### Personal Data Export, Deletion & Retention

The Account settings page provides an authenticated JSON export and an account
deletion workflow. Exports include account/profile fields, health profile
fields, health records (including the owner's notes), and report metadata
(including original filenames and processing status). They do not include
passwords, tokens, credentials, profile-photo bytes, report files, OCR/extracted/
reviewed text, or structured OCR result rows. Exports are generated in memory
for the response and marked `no-store`; no persistent public export file is
created.

Account deletion requires an authenticated POST, CSRF protection, and typing
`DELETE`. It removes the account and cascading health/profile/report metadata,
plus associated private report files and the profile photo. Filesystem cleanup
is not transactional: if a later file deletion fails, the account remains
active and the UI reports failure, but earlier files in that attempt may
already be gone. This is not guaranteed secure erasure; backups and storage
device remnants may persist.

Private report retention is disabled by default:
`DJANGO_REPORT_RETENTION_DAYS=0`. Set a positive value to define the age cutoff.
Only reports older than that cutoff and not in `processing` status are eligible.
Review with:

```powershell
python manage.py purge_expired_reports --dry-run
```

Actual cleanup requires an explicit `--confirm` and `DJANGO_ENV=production`:

```powershell
python manage.py purge_expired_reports --confirm
```

The command is not scheduled or run automatically. Unsafe/out-of-root paths
and filesystem failures are not deleted; missing files are treated as already
removed and their eligible metadata can be cleaned. Cleanup output contains
counts only, not report contents or paths.

### Report Traceability and Review Reliability

Structured report rows carry owner-private source metadata when available:
PDF page numbers, image source identifiers, DOCX paragraph/table/row/column
references, or XLSX worksheet and cell references. Missing provenance is shown
explicitly as unavailable. Extraction quality is displayed as `HIGH`, `MEDIUM`,
`LOW`, or `MANUAL REVIEW REQUIRED`; these labels describe extraction ambiguity,
not medical certainty.

The review table supports measurement name, decimal value, unit, reference
range and report-date corrections. Invalid or non-finite numbers, ambiguous
units, unknown source values and conflicts remain visible and require review.
Duplicate/conflict warnings never discard rows: repeated measurements are
preserved, incompatible units and dates are not merged, and manual corrections
are retained if a report is reprocessed. No external OCR or AI API is used.

The report detail page now lists readable source references beside each
structured result: PDF pages, image source indices, DOCX paragraph/table/row/
column locations, or XLSX worksheet/cell/row references. If no location is
available, the UI states that provenance is unavailable rather than inventing
a source.

### Analytics Performance and Scaling

The analytics dashboard fetches one owner-scoped, column-limited Pandas
DataFrame and reuses it across chart, trend, insight, period-comparison and
multi-metric calculations. Repeated health-record SQL queries were removed
from that shared dashboard path. Chart rolling averages use vectorized Pandas
operations instead of reconstructing trend DataFrames.

The health-record list uses 25-record pages with descending recorded time,
created time and primary-key ordering. This keeps pages stable and prevents
loading every health record into ordinary list responses. Health-record
database indexes cover the owner/date and owner/type/date access patterns.

Analytics responses are not cached. A Django cache would require reliable
record-change invalidation and strongly bounded user/filter keys; because
existing health-record writes are spread across create, update and delete
paths, avoiding cache storage is the safer privacy choice. No health or
report content is cached.

### Production Infrastructure Foundation (Phase 12 — Linux VPS, No Docker)

HealthIQ prepares traditional Linux VPS deployment while keeping SQLite as the local development default:

- **Database:** Supports PostgreSQL (`DJANGO_DB_ENGINE=postgresql`, `psycopg[binary]`) with `CONN_MAX_AGE`, `CONN_HEALTH_CHECKS`, SSL mode validation (`disable` rejected in production), and fail-safe `ImproperlyConfigured` checks.
- **WSGI & Reverse Proxy:** Templates under `deploy/` for **Gunicorn** (`deploy/gunicorn.conf.py`), **systemd** (`deploy/systemd/healthiq-gunicorn.service`, `healthiq-backup.service`/`.timer`), and **Nginx** (`deploy/nginx/healthiq.conf`).
- **Static Files:** **WhiteNoise** (`CompressedManifestStaticFilesStorage` in production, `CompressedStaticFilesStorage` in dev) with strict separation from private storage.
- **Backup & Restore:** `HealthIQ/scripts/backup_postgres.py` (timestamped `pg_dump`, SHA-256 manifest, `pg_restore --list`, retention pruning) and `HealthIQ/scripts/restore_postgres.py` (integrity check, explicit `--confirm-target`, `--dry-run`).
- **CI:** `.github/workflows/ci.yml` runs dependency install, Django checks, migration dry-run, synthetic `check --deploy`, `compileall`, `git diff --check`, and the full Django test suite.
- **Note:** Deployment configs are prepared and unit-tested locally with synthetic data/mocked binaries; HealthIQ has **not** been deployed to a live server.

### Production Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for Linux VPS setup, PostgreSQL configuration, backup/restore, Gunicorn/Nginx/systemd templates, monitoring, and rollback procedures.

### Personalized Health Insights & Explainable Analytics (`ai_engine`, `analytics_engine`)

HealthIQ includes a local, fully offline intelligence layer accessible at `/insights/` (`ai_engine:dashboard`), via JSON at `/insights/api/` (`ai_engine:api`), and summarized on `/dashboard/` without adding extra SQL queries:

- **Combined Signal Sources:** Reuses `analytics_engine` trends, `compare_date_ranges()` period comparisons (weekly, monthly, and selected-range), recording cadence/consistency summaries, daily-aggregated Pearson/Spearman correlations (`scipy.stats`), Phase 9–10 `ml_engine` forecasts (explicitly marked experimental), and `IsolationForest` statistical outliers.
- **Correlation Analysis (`analytics_engine/services/correlations.py`):** Averages repeated same-day measurements per local date before pairing, requires at least **6** overlapping calendar days, excludes constant/zero-variance series and cross-unit `°C` vs. `°F` pairs, highlights Spearman rank correlation when IQR outliers, method divergence (`>= 0.25`), or small samples (`< 15` days) are present, and never implies causation.
- **Period Comparisons (`analytics_engine/services/period_summary.py`):** Reuses `compare_date_ranges()` to produce readable last-7-days vs. prior-7-days, month-to-date vs. previous month, and optional selected-range summaries with explicit missing-period, small-sample, and zero-baseline warnings.
- **Transparent Prioritization & Explainability:** Ranks insights using documented statistical weights (deviation magnitude, classification category, data sufficiency, recency, historical consistency, and repeated observations—never medical-risk scores). Distinguishes `ordinary_observation`, `statistical_outlier`, `insufficient_data`, `uncertain_pattern`, and `significant_change`. Every insight exposes baseline, current value/estimate, absolute/percentage delta (when mathematically valid), supporting observation count, method, model version (where applicable), limitations, generated timestamp, and non-diagnostic disclaimer.
- **Insight History & User Controls (`HealthInsightRecord`):** Stores only minimal aggregate statistical evidence and metadata (no raw health series, notes, or report files), deduplicated by `(user, fingerprint)`. Users can filter by metric, category, and status, inspect evidence details, and mark insights as reviewed, dismissed, or reopened via CSRF-protected `POST` actions. Account deletion cascades to remove all owner-scoped insight records.
- **Local-Only & Informational:** Runs entirely on Python, `pandas`, `numpy`, `scipy`, `scikit-learn`, and Django with zero external AI/LLM/cloud APIs. Outputs are informational statistical summaries only and are not medical advice, diagnosis, or emergency detection.

> **Migration note:** `ai_engine/migrations/0001_initial.py` creates `HealthInsightRecord`. In line with Phase 11 safety rules, it has **not** been applied to the real `db.sqlite3` database; run `python manage.py migrate` manually when ready.

### Local Machine Learning & Reliability Monitoring (`ml_engine`)

HealthIQ includes a local, offline `ml_engine` app built with `scikit-learn`, `pandas`, `numpy`, and `joblib` (zero external ML APIs or cloud services):

- **Architecture:** Modular services separated from Django views (`dataset.py`, `features.py`, `splitting.py`, `evaluation.py`, `persistence.py`, `training.py`, `prediction.py`, `anomaly.py`, `charts.py`, `overview.py`) backed by owner-isolated private filesystem storage (`HealthIQ/private_ml_models/`).
- **Supported Algorithms:** `LinearRegression` (with `StandardScaler`), `RandomForestRegressor` (with `StandardScaler`, `n_jobs=1`), and `IsolationForest` (with `RobustScaler`, `n_jobs=1`).
- **Data Preparation & Leakage Prevention:** Uses only the authenticated user's records; separates incompatible units (`°C` vs. `°F`, systolic vs. diastolic); drops invalid, non-finite, or future timestamps; averages exact duplicate timestamps deterministically; excludes `notes` and personal identifiers; builds strictly causal lagged/temporal features (`shift(1)` lags); and uses chronological train/test splits with `StandardScaler` fitted exclusively on the training split.
- **Model Lifecycle Management:** Versioned registry (`schema_version: "2.0"`) protected by cross-platform in-process and lockfile concurrency guards, atomic temp-file `fsync` + replace writes, pre-promotion artifact verification, safe replacement that keeps the prior verified model for rollback, controlled retirement (`POST /ml/models/retire/`), rollback (`POST /ml/models/rollback/`), version history API (`GET /ml/models/versions/`), and sanitized failed/interrupted training attempt logs.
- **Training Safety & Resource Limits:** Exclusive per-`(user, metric, algorithm)` training locks prevent accidental duplicate concurrent training; stale locks from interrupted runs are recovered and recorded; local observation caps (`5,000` newest rows) and soft duration limits (`30s`) bound resource usage; failed training never replaces the previous verified active model.
- **Minimum Data Requirements:** At least **12** cleaned chronological observations for `LinearRegression` and `IsolationForest`, and **20** for `RandomForestRegressor`. Metrics below threshold are rejected cleanly without fabricated fallback data.
- **Evaluation, Freshness & Reliability:** Reports chronological holdout `MAE`, `RMSE`, `R²` (when `n_test >= 2` and target variance is non-zero), persistence and training-mean baseline comparisons, live holdout actual-vs-predicted charts (without storing raw datasets in model artifacts), evaluation date, train/holdout counts, model compatibility checks (feature schema, unit, estimator class, scikit-learn version), and staleness warnings (age ≥ 30 days or ≥ 5 new observations). Models are never marked production-ready solely from good metrics (`is_production_ready=False`, `is_medically_validated=False`).
- **Prediction & Anomaly Limitations:** Forward predictions (1–14 days) are recursive experimental extrapolations; empirical residual intervals are included only when justified (`>= 3` test points and positive residual spread) and are explicitly **not** clinical confidence intervals. `IsolationForest` identifies statistical deviations relative to the user's own median/IQR baseline, persists minimum-information owner-scoped anomaly history (`anomaly_history.json`, max 50 entries), and never emits medical diagnosis or emergency claims.
- **Local Execution & Privacy:** Accessible via `/ml/` (`ml_engine:dashboard`) and integrated into `/dashboard/`. Artifacts are stored outside `MEDIA_ROOT` under `<sha256(user_id)>/`, verified with metadata schema validation, SHA-256, and Django `salted_hmac` before `joblib.load()`, and never store raw health records or uploaded user files.

---

## Technology Stack

- **Backend:** Python 3.13.14, Django 6.1.4, `django-allauth[socialaccount]` 65.23.2
- **Database:** SQLite (`HealthIQ/db.sqlite3`)
- **OCR & Document Processing (Local / Offline):** `rapidocr` 3.10.1, `onnxruntime` 1.32.0 (bundled ONNX models), `opencv-python-headless` 5.1.0.95, `pymupdf` 2.3, `pillow` 13.0.0, `python-docx` 1.2.0, `openpyxl` 3.1.5, `defusedxml` 0.7.1
- **Analytics & Visualization:** `pandas` 3.1.2, `numpy` 2.5.5, `plotly` 7.2.0
- **Frontend:** Django Templates, custom CSS (`static/css/auth.css`), vanilla JavaScript (`static/js/`), and the Plotly.js bundle supplied by the installed Python `plotly` package and served locally

See [TECH_STACK.md](TECH_STACK.md) for the full dependency breakdown and library purposes.

---

## Project Structure

```text
HealthIQ-AI-Health-Analytics-Platform/
├── .env.example                 # Safe placeholder environment variables
├── .gitignore                   # Excludes db.sqlite3, private uploads, .env, venv
├── README.md
├── ARCHITECTURE.md
├── TECH_STACK.md
├── FEATURES.md
├── SECURITY.md
└── HealthIQ/
    ├── manage.py
    ├── requirements.txt
    ├── config/                  # settings.py, urls.py, wsgi.py, asgi.py
    ├── accounts/                # Custom email User, dashboard, profile & auth views
    ├── health_profiles/         # One-to-one HealthProfile model, BMI, forms & views
    ├── health_records/          # Typed HealthRecord CRUD + Phase 6.2 integration
    ├── analytics_engine/        # pandas/Plotly descriptive analytics & insights services
    ├── ml_engine/               # Local scikit-learn ML pipeline, evaluation, prediction & anomaly detection
    ├── ai_engine/
    │   └── services/            # glossary.py, terminology.py, health_values.py, report_explanations.py
    ├── report_analyzer/
    │   ├── migrations/          # 0001–0004 (additive HealthReport migrations)
    │   ├── services/            # validation.py, ocr.py, images.py, pdf.py, documents.py, table_extractor.py, processor.py
    │   ├── constants.py         # Size, page, dimension, ZIP, and MIME limits
    │   ├── storage.py           # PrivateReportStorage outside MEDIA_ROOT
    │   └── signals.py           # Deletes private file on HealthReport deletion
    ├── static/                  # css/auth.css, js/*.js
    └── templates/               # accounts, account (allauth), health_profiles, health_records, report_analyzer, dashboard.html
```

---

## Installation & Local Setup

### Prerequisites
- Python **3.13** (verified with `3.13.14`)
- No Tesseract installation is required — RapidOCR bundles its ONNX models inside the Python package.

### 1. Clone the repository

```powershell
git clone https://github.com/anshbhatnagara-gif/HealthIQ-AI-Health-Analytics-Platform.git
cd HealthIQ-AI-Health-Analytics-Platform\HealthIQ
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(Or with `uv`: `uv venv venv --python 3.13` and `uv pip install -r requirements.txt`.)*

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the placeholders from `.env.example` into your shell environment (note: `config/settings.py` reads `os.environ` directly and does **not** automatically load a `.env` file).

`DJANGO_SECRET_KEY` is **mandatory**. The project defaults to development mode
when `DJANGO_ENV` is omitted; production deployments must explicitly set
`DJANGO_ENV=production`. In production, `DEBUG` defaults to false and an
explicit `DJANGO_DEBUG=true` is rejected. Production also requires a randomly
generated secret key of at least 50 characters and explicit allowed hosts.

```powershell
$env:DJANGO_SECRET_KEY = "replace-with-a-long-random-secret-key"
$env:DJANGO_ENV = "development"
$env:DJANGO_DEBUG = "true"
```

For production, also configure `DJANGO_ALLOWED_HOSTS`, a non-console
`DJANGO_EMAIL_BACKEND`, `DJANGO_DEFAULT_FROM_EMAIL`, and the backend's required
environment variables. Secure cookies are enabled automatically. HTTPS
redirects default on in production. If TLS terminates at a reverse proxy, set
`DJANGO_TRUST_PROXY_SSL_HEADER=true` only when the trusted proxy removes any
client-supplied `X-Forwarded-Proto`, writes the actual scheme itself, and direct
access to Django is blocked. Otherwise leave it unset and configure the web
server so Django can determine the HTTPS scheme correctly. Enable HSTS only
after verifying HTTPS for the site and all subdomains. The dashboard's Plotly.js
is served from the installed Plotly Python package, not a third-party CDN.
`DJANGO_STATIC_ROOT` defaults to
`HealthIQ/staticfiles/` and is separate from the source `static/` directory.
Run `python manage.py collectstatic --noinput` during deployment to collect
project assets and the local Plotly bundle. The application does not
automatically load `.env` files.

### 5. Apply database migrations

```powershell
python manage.py migrate
```

### 6. Run the development server

```powershell
python manage.py runserver
```

Visit `http://127.0.0.1:8000/accounts/login/` (verification emails are printed to the terminal console because `MAILERS` uses `django.core.mail.backends.console.EmailBackend`).

---

## Running Checks & Tests

```powershell
# Django system check
python manage.py check

# Verify no unapplied model changes
python manage.py makemigrations --check --dry-run

# Run focused report analyzer & explanation tests
python manage.py test report_analyzer ai_engine

# Run the full test suite (uses an ephemeral SQLite test database)
python manage.py test
```

Latest verified test suite run prior to adding documentation (at commit `ea3a080`):
- `manage.py check`: `System check identified no issues (0 silenced).`
- `manage.py makemigrations --check --dry-run`: `No changes detected`
- Full Django test suite: **197 tests — OK** (including unmocked local RapidOCR end-to-end tests on synthetic PNG/JPEG images and scanned PDFs).

---

## Screenshots

Screenshots are not yet included in this repository. Planned captures:

- `docs/screenshots/dashboard.png` — *Placeholder: Analytics dashboard with Plotly charts and period insights*
- `docs/screenshots/health-record-detail.png` — *Placeholder: Health record detail view with Phase 6.2 explanation*
- `docs/screenshots/report-upload.png` — *Placeholder: Multi-format medical report upload form*
- `docs/screenshots/report-detail-ocr.png` — *Placeholder: Report detail page with editable Extracted Lab Results table, OCR warning banner, and Phase 6.3 explanation*

---

## Limitations & Roadmap

### Current Limitations
- **Offline OCR accuracy:** RapidOCR may misread digits, decimals, or units on skewed, blurry, or low-contrast photos (e.g., reading `g/dL` as `7p/6`). Low-confidence or unrecognized items require manual review.
- **No automatic clinical interpretation:** HealthIQ does not classify values as normal/abnormal, calculate diagnoses, or replace laboratory reference intervals.
- **Complex table layouts:** Dual-panel side-by-side lab tables or multi-line wrapped cell text may require manual editing in the review table.
- **Synchronous processing:** Upload OCR (`RapidOCR`) and ML training (`scikit-learn`) run inside the web request (bounded by page, size, `n_jobs=1`, and wall-clock limits) rather than a background task queue. For higher-concurrency production hosting, offloading these to an async worker queue is recommended.
- **Development email backend:** Confirmation emails currently print to the console; production SMTP is not configured.
- **Google OAuth deferred:** `allauth.socialaccount.providers.google` is listed in `INSTALLED_APPS`, but OAuth flows and credentials are intentionally deferred.
- **Page-level provenance in explanations:** `ReportExplanationEntry.page_number` remains `None` because stored text is flat; PDF OCR page numbers are surfaced in `ocr_warning`.

### Planned Next Steps
- Production deployment configuration (PostgreSQL, WSGI/ASGI server, HTTPS, SMTP email backend).
- Background task queue for long OCR jobs.
- Expanding the curated glossary (`ai_engine/services/glossary.py`) with additional common lab analytes.
- Optional structured export and page-indexed provenance storage.
- Google OAuth integration (currently deferred).
