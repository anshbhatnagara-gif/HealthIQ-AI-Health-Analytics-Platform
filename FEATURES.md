# HealthIQ — Features Status

This document distinguishes accurately between **implemented**, **partially implemented**, **deferred**, and **planned** functionality based on the actual codebase.

---

## Implemented Features

### Production Infrastructure Foundation (Phase 12 — Linux VPS, No Docker)
- **PostgreSQL Support:** Configurable `DJANGO_DB_ENGINE=postgresql` with `psycopg[binary]`, health checks, persistent connections, SSL enforcement, and fail-safe missing-setting validation (SQLite preserved for local development).
- **WSGI, Reverse Proxy & systemd:** Reference templates for Gunicorn, Nginx, and hardened systemd units/backup timers under `deploy/`.
- **Static Asset Optimization:** WhiteNoise middleware with gzip/brotli compression and manifest-based hashing in production.
- **Backup & Restore Utilities:** `HealthIQ/scripts/backup_postgres.py` (timestamped `pg_dump`, SHA-256 manifest, `pg_restore --list`, retention pruning) and `restore_postgres.py` (integrity verification, explicit `--confirm-target`, `--dry-run`).
- **Health Checks & Logging:** Enhanced `/healthz/` probing DB + essential private storage roots without leaking details; optional JSON logging and extended credential redaction.
- **Automated CI:** GitHub Actions workflow (`.github/workflows/ci.yml`) covering dependency install, Django checks, synthetic `--deploy` check, migration dry-run, compilation, whitespace check, and full test suite.

- **Phase 13 QA & Release Certification:** End-to-end synthetic QA across auth, profiles, records, analytics, multi-format reports, ML lifecycle, AI insights, security headers, XSS escaping, and owner isolation verified locally. Live VPS deployment, database cutover, and async job queues remain out of scope for Phase 13.

### Accounts & Authentication (`accounts`)
- Email-only custom `User` model (`USERNAME_FIELD = 'email'`, no username).
- Signup with full name and Terms of Use / Privacy Policy acceptance timestamps (`HealthIQSignupForm`).
- Login, logout (`POST`-only), password change, password reset templates, and email verification templates via `django-allauth`.
- Account profile view, edit profile (full name + validated JPEG/PNG/WebP photo ≤ 5 MB and ≤ 4000×4000 px), and account settings.
- Dashboard showing owner-scoped record counts, report counts, and verification status.

### Health Profiles (`health_profiles`)
- One-to-one `HealthProfile` linked to each user.
- Editable fields: date of birth, gender, height (`cm`), weight (`kg`), blood group, allergies, medical conditions, medications.
- Derived `bmi` property and `is_complete` flag.

### Health Records (`health_records`)
- Owner-scoped list, create, detail, edit, and delete views.
- Four supported measurement types with unit enforcement at both model (`clean()`) and database (`CheckConstraint`) levels:
  - Blood Pressure (`systolic`, `diastolic` in `mmHg`, `systolic > diastolic`)
  - Heart Rate (`BPM`)
  - Blood Glucose (`mg/dL`)
  - Body Temperature (`°C` or `°F`)
- Rejection of future `recorded_at` timestamps.
- Owner-scoped health-record list pagination (25 records per page) with deterministic ordering.

### Descriptive Analytics Engine (`analytics_engine`)
- Date-range filtering with validation (`AnalyticsDateRangeForm`).
- Unit-aware descriptive statistics (`count`, `mean`, `min`, `max`).
- Weekly and monthly period series.
- Equal-length previous-period comparisons.
- Recording cadence (`active_days`, `median_gap_days`).
- First-vs-latest chronological trend summaries.
- Interactive Plotly line charts embedded via `json_script`.
- Owner-filtered analytics fetch one column-limited DataFrame and reuse it across chart/trend/comparison calculations.
- Vectorized chart rolling averages avoid repeated trend DataFrame reconstruction.
- Synthetic 1,000-record benchmark coverage verifies one owner-scoped analytics SQL query and stable pagination.
- Analytics are not cached to avoid stale or cross-user sensitive analytics; cache invalidation was not deemed reliable enough.

### Personalized Health Insights & Explainable Analytics (`ai_engine`, `analytics_engine`)
- **Unified Local Insights Engine (`ai_engine/services/insights_engine.py`):** Combines historical trends, weekly/monthly/selected-range period comparisons, recording cadence/consistency, daily-aggregated metric correlations, Phase 9–10 ML forecasts (marked experimental), and `IsolationForest` statistical outliers into plain-language, owner-scoped observations.
- **Correlation Analysis (`analytics_engine/services/correlations.py`):** Computes Pearson and Spearman correlations using `scipy.stats` after averaging repeated same-day measurements per local date; enforces a 6-day minimum overlap, rejects zero-variance series and cross-unit `°C` vs. `°F` pairs, highlights Spearman when IQR outliers / method divergence / small samples (`< 15` days) occur, and never implies causation.
- **Historical Period Comparisons (`analytics_engine/services/period_summary.py`):** Reuses `compare_date_ranges()` to generate readable weekly, monthly, and optional selected-range summaries with explicit missing-data, small-sample, and zero-baseline handling.
- **Transparent Prioritization & Explainability:** Ranks observations using documented statistical weights (deviation magnitude, classification, data sufficiency, recency, historical consistency, repeated observations—no arbitrary medical-risk scores). Distinguishes `ordinary_observation`, `statistical_outlier`, `insufficient_data`, `uncertain_pattern`, and `significant_change`. Every insight exposes baseline, current value/estimate, absolute/percentage delta (where valid), supporting sample count, method, model version (if applicable), limitations, generated timestamp, and non-diagnostic disclaimer.
- **Dashboard Integration & Insight History (`HealthInsightRecord`):** Dedicated `/insights/` workspace, JSON endpoint (`/insights/api/`), and `/dashboard/` summary section preserving light/dark themes and responsive layout. Users can filter by metric, category, and status, inspect evidence details, and mark insights as reviewed, dismissed, or reopened via CSRF-protected `POST` actions. Stores only minimal aggregate statistical metadata (no raw datasets or notes) and cascades cleanly on account deletion. *(Migration `ai_engine/migrations/0001_initial.py` generated; not applied to the real database.)*

### Local Machine Learning, Reliability & Monitoring (`ml_engine`)
- **Supported Metrics (unit-separated):** Blood Pressure — Systolic (`mmHg`), Blood Pressure — Diastolic (`mmHg`), Heart Rate (`BPM`), Blood Glucose (`mg/dL`), Body Temperature (`°C`), and Body Temperature (`°F`).
- **Algorithms:** `LinearRegression` baseline (`>= 12` cleaned observations), `RandomForestRegressor` (`>= 20` cleaned observations, `n_jobs=1`), and `IsolationForest` anomaly detection (`>= 12` cleaned observations with non-zero variance, `n_jobs=1`).
- **Data Preparation & Leakage Prevention:** Owner-scoped queries exclude `notes` and PII; non-finite/out-of-bounds/future records are dropped; duplicate timestamps are averaged deterministically; features use strictly causal past lags (`shift(1)`); chronological train/test splits enforce `max(train_ts) < min(test_ts)`; scalers are fitted strictly on training data.
- **Model Lifecycle Management:** Version history (`schema_version: "2.0"`), active/verified/retired/failed lifecycle tracking, safe replacement with pre-promotion integrity check, controlled model retirement (`POST /ml/models/retire/`), safe rollback to previously verified models (`POST /ml/models/rollback/`), failed/interrupted training attempt history, and cross-platform atomic registry + training locks.
- **Evaluation & Readiness:** Chronological holdout `MAE`, `RMSE`, `R²` (when `n_test >= 2` and variance > 0), persistence and training-mean baseline comparisons with percentage deltas, evaluation timestamp, train/holdout counts, live actual-vs-predicted holdout comparison charts, small-dataset warnings (`< 30` observations), and synthetic-benchmark notes. Models are never marked production-ready solely on metrics (`is_production_ready=False`, `is_medically_validated=False`).
- **Prediction Reliability:** Validates model freshness (staleness after 30 days or 5+ new observations), feature schema compatibility, unit/estimator match, and forecast horizon (`1–14` days). Clearly distinguishes `insufficient_data`, `model_not_trained`, `model_retired`, `model_incompatible`, `artifact_rejected`, `model_load_failed`, and `prediction_failed`. Empirical 95% residual intervals are shown only when justified (`n_test >= 3`, positive residual SD) and are explicitly labeled non-clinical.
- **Anomaly Monitoring & History:** Explainable `IsolationForest` statistical deviations anchored to median/IQR baselines without medical diagnosis or emergency claims; maintains deduplicated, minimum-information owner-scoped history (`anomaly_history.json`, capped at 50 entries).
- **Training Safety & Security:** Duplicate concurrent training protection, stale-lock recovery for interrupted runs, atomic temp-file writes, cleanup of orphaned temp artifacts, resource limits (`5,000` observations, `30s` soft timeout), CSRF-protected POST lifecycle endpoints, version query API (`GET /ml/models/versions/`), and HMAC/SHA-256 verification before deserialization inside `HealthIQ/private_ml_models/`.

### Multi-Format Medical Report Upload & Local OCR (`report_analyzer`)
- Supported formats with magic-byte + structural validation:
  - **PDF** (`.pdf`) — up to 100 MB, 500 pages, 25 OCR pages, 200 DPI cap.
  - **Images** (`.jpg`, `.jpeg`, `.png`, `.webp`) — up to 20 MB, 16–8000 px per side, 40 MP max, single-frame only.
  - **DOCX** (`.docx`) — up to 25 MB, paragraphs and tables, tab-separated output.
  - **XLSX** (`.xlsx`) — up to 25 MB, up to 20 sheets / 10,000 rows per sheet / 100 columns / 100,000 cells, read-only cached values only.
- Explicitly rejected: legacy Office (`.doc`, `.xls`), macro-enabled Office (`.docm`, `.xlsm`), animated WEBP, scripts/executables, extension/content mismatches, encrypted PDFs/ZIPs, malformed files, empty files, ZIP bombs, and XXE XML payloads.
- Private file storage (`PrivateReportStorage`) outside `MEDIA_ROOT`, hashed user folder + UUID filename + canonical extension.
- Offline local OCR via **RapidOCR + ONNX Runtime** using bundled `.onnx` models (no Tesseract, no external APIs).
- Hybrid PDF handling: extracts native selectable text per page first, falling back to bounded local OCR only for pages without selectable text.
- Spatial bounding-box row reconstruction preserving original detection order in `raw_ocr_text` and reconstructed table rows in `extracted_text`.
- Structured lab row extractor (`table_extractor.py`) supporting:
  - `\t`, `|`, wide-space, and inline space-separated rows
  - Optional numbered row prefixes (`1. ...`)
  - Standalone, space-separated, and attached units (`5%`, `96.80mg/dL`, `mg/dL`, `g/dL`, `%`, etc.)
  - Inequality and phrase reference ranges (`< 100`, `4.0 - 6.0`, `4.0% - 6.0%`, `Less than 200`)
  - Abnormal flags (`H`, `L`, `HIGH`, `LOW`, `CRIT`, `CRITICAL`, `*`)
  - Unrecognized OCR unit preservation (e.g., `7p/6` kept verbatim and marked `manual_review_required`, never silently converted)
  - Empty-row removal, duplicate/conflict warnings, and provenance-preserving repeat measurements
- Phase 8.2 source and review metadata:
  - PDF page provenance, image source identifiers, DOCX paragraph/table/row/column provenance, and XLSX worksheet/cell references when available.
  - Explicit `HIGH`, `MEDIUM`, `LOW`, or `MANUAL REVIEW REQUIRED` extraction quality labels.
  - Decimal/range validation for extracted values and ISO report-date correction.
  - Duplicate/conflict detection that preserves every source row; incompatible units and dates are never merged.
  - Manual corrections and provenance remain attached to rows, and reprocessing preserves manually reviewed values.
- Clear OCR status labels: `OCR completed`, `OCR completed with warnings`, `Manual review required`, `OCR unavailable`, `OCR failed`, `Not used`.
- Owner-scoped editable **Extracted Lab Results** table (`POST /health-reports/review-results/<pk>/`) and raw text review (`POST /health-reports/review/<pk>/`) that never alter `raw_ocr_text` or `extracted_text`.
- Attachment-only downloads with validated MIME type and `X-Content-Type-Options: nosniff`.
- CSRF-protected, POST-only delete with private file cleanup (`post_delete` signal + explicit pre-delete).

### Curated Educational Explanations (`ai_engine`)
- **Phase 6.1 Glossary & Lookup:** 14 curated terms with authoritative source links and no numeric reference ranges:
  - Blood pressure, Systolic blood pressure, Diastolic blood pressure
  - Heart rate, Blood glucose, Estimated average glucose (eAG)
  - Body temperature, BMI (body mass index)
  - Cholesterol, HDL, LDL, Triglycerides
  - Hemoglobin, HbA1C (hemoglobin A1C)
- **Phase 6.2 Health Value Explanations:** Neutral explanations on `health_record_detail.html` excluding private notes and internal IDs.
- **Phase 6.3 / 6.4 Report Explanations:** Consumes matched or user-reviewed structured lab rows (or extracted text fallback). Separates distinct tests sharing a glossary concept (e.g., `Blood Glucose Fasting` vs. `Blood Glucose PP (2 Hours)`), maps `Estimated Average Glucose` and `HbA1C` to their own entries, refuses to explain uncertain/low-confidence values, displays OCR uncertainty notices, preserves source references when available and preserves educational disclaimers. PDF rows can identify a page number and image rows can identify an image/source index; DOCX provenance identifies paragraph, table, row and column structure, and XLSX provenance identifies worksheet, row and cell references. This is structural/page-level provenance, not pixel-level visual coordinates. When a source location cannot be established, the implementation explicitly marks provenance unavailable. Extraction confidence describes extraction ambiguity, not medical certainty.

---

## Partially Implemented Features

- **Email Delivery:** Verification and password-reset flows are implemented via `django-allauth`, but `MAILERS` uses Django's `console.EmailBackend` (SMTP is not configured).
- **Per-Entry Explanation Navigation:** Structured rows display readable PDF/DOCX/XLSX/image source references, but report explanations do not yet create direct page/cell hyperlinks or PDF navigation.
- **Complex Table Layouts:** Standard row-aligned tables extract reliably, while severely skewed photos, dual-column side-by-side lab panels, or wrapped multi-line cell labels may require manual editing in the review table.
- **External Production Operations:** HTTPS hosting, SMTP delivery, database migration application, backups and a production WSGI/ASGI server require deployment-specific configuration.

---

## Deferred Functionality

- **Google OAuth:** `allauth.socialaccount.providers.google` is listed in `INSTALLED_APPS`, but social login URLs, credentials, and provider flows are intentionally deferred.
- **External AI / LLM APIs:** No OpenAI, Gemini, Groq, or cloud OCR integrations are implemented; all extraction and explanation are local and rule-based.
- **Automated Clinical Diagnosis / Classification:** Intentionally out of scope; HealthIQ never classifies measurements as normal/abnormal, validates ML outputs clinically, or offers medical advice.

---

## Future Roadmap

- Configure production SMTP email and, if required, PostgreSQL plus a managed WSGI/ASGI deployment.
- Move report OCR processing to an asynchronous background queue (e.g., Celery or Django Q).
- Expand the curated Phase 6.1 glossary with additional routine lab analytes (e.g., creatinine, TSH, CBC components).
- Add page-indexed extraction storage so report explanations can link directly to source page numbers.
- Optionally implement Google OAuth with environment-provided credentials.
- Add UI screenshots to `docs/screenshots/`.
