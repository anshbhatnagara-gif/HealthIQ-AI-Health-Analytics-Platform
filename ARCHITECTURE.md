# HealthIQ — System Architecture

This document describes the actual implemented architecture of the HealthIQ Django project inside `HealthIQ/`.

---

## 1. High-Level Django Architecture

HealthIQ follows a modular, server-rendered Django monolith organized into six domain apps orchestrated by `config/`:

```mermaid
flowchart TD
    Browser["Browser (HTML / CSS / Vanilla JS / Plotly.js)"]
    Urls["config/urls.py"]
    Accounts["accounts\n(Auth, Dashboard, Profile)"]
    Profiles["health_profiles\n(HealthProfile, BMI)"]
    Records["health_records\n(HealthRecord CRUD)"]
    Reports["report_analyzer\n(Upload, OCR, Table Review, Download)"]
    Analytics["analytics_engine\n(Descriptive Stats, Insights, Charts)"]
    ML["ml_engine\n(Local ML Training, Forecast, Outliers)"]
    AI["ai_engine\n(Curated Glossary & Rule-Based Explanations)"]
    DB[("SQLite\nHealthIQ/db.sqlite3")]
    PrivateFS[("PrivateReportStorage\nHealthIQ/private_report_uploads/")]
    PrivateML[("PrivateModelStorage\nHealthIQ/private_ml_models/")]
    MediaFS[("MEDIA_ROOT\nprofile_photos/")]

    Browser --> Urls
    Urls --> Accounts
    Urls --> Profiles
    Urls --> Records
    Urls --> Reports
    Urls --> ML
    Accounts --> Analytics
    Accounts --> ML
    ML --> Records
    Records --> AI
    Reports --> AI
    Analytics --> Records
    Accounts --> DB
    Profiles --> DB
    Records --> DB
    Reports --> DB
    Reports --> PrivateFS
    ML --> PrivateML
    Accounts --> MediaFS
```

### URL Routing (`config/urls.py`)
| Prefix | Target App | Purpose |
|---|---|---|
| `/admin/` | `django.contrib.admin` | Django admin site |
| `/accounts/login/`, `/accounts/signup/` | `allauth.account.views` | Custom-templated login & signup (`HealthIQSignupForm`) |
| `/accounts/` | `allauth.account.urls` | Verification, password reset/change endpoints |
| `/` | `accounts.urls` | `/dashboard/`, profile, edit profile, settings, data export, confirmed account deletion, logout, verification endpoints |
| `/health-profile/` | `health_profiles.urls` | Health profile view & edit |
| `/health-records/` | `health_records.urls` | Health record list, add, detail, edit, delete |
| `/health-reports/` | `report_analyzer.urls` | Upload, list, detail, review text, review results, download, delete |
| `/ml/` | `ml_engine.urls` | Local ML workspace, training (`POST`), prediction/anomaly/version JSON endpoints, model rollback & retirement (`POST`) |
| `/insights/` | `ai_engine.urls` | Personalized insights dashboard, owner-scoped history filtering, review/dismiss/reopen (`POST`), JSON API (`/insights/api/`) |

---

## 2. Application Modules

### `accounts`
- Custom `User` model (`AUTH_USER_MODEL = 'accounts.User'`) authenticating by `email` (no `username` field).
- Stores `full_name`, `profile_photo` (`ImageField`), `terms_accepted_at`, `privacy_accepted_at`.
- `dashboard` view aggregates `analytics_engine` chart payloads, period insights, record totals, and owner-scoped `HealthReport` count.
- `services/data_lifecycle.py` builds a versioned owner-only JSON export in memory and performs confirmed account deletion with prevalidated file cleanup. Export excludes credentials, report files, OCR text, and structured OCR results.

### `health_profiles`
- `HealthProfile` model (`OneToOneField` to `User`) storing demographics, anthropometrics (`height_cm`, `weight_kg`), `blood_group`, allergies, conditions, and medications.
- Computes `bmi` and `is_complete` dynamically without persisting derived values.

### `health_records`
- `HealthRecord` model with strict `RecordType` (`blood_pressure`, `heart_rate`, `blood_glucose`, `body_temperature`) and `Unit` validation enforced via both `clean()` (called inside `save()`) and three database `CheckConstraint`s (`healthrec_valid_record_shape`, `healthrec_valid_bp_values`, `healthrec_valid_temperature`).
- `health_record_detail` invokes `ai_engine.services.health_values.explain_health_record(record)` (Phase 6.2).

### `analytics_engine`
- Pure service layer (no models):
  - `records.py`: Owner-scoped queryset to `pandas.DataFrame` conversion with timezone-aware date filtering.
  - `descriptive.py`: Finite-value descriptive statistics (`count`, `mean`, `min`, `max`, etc.).
  - `metrics.py`: Unit-separated metric summaries (never mixes incompatible units such as `°C` and `°F`).
  - `insights.py`: Weekly/monthly period series, equal-length previous-period comparisons, recording cadence (`active_days`, `median_gap_days`), and first-vs-latest chronological summaries.
  - `charts.py`: Serializes Plotly figures (`data`, `layout`, `config`) embedded safely via Django's `json_script` template tag and rendered by `static/js/analytics_dashboard.js`.
  - `correlations.py`: Owner-isolated, daily-aggregated Pearson and Spearman correlation service (`scipy.stats`) enforcing minimum overlapping days (`6`), zero-variance rejection, cross-unit `°C`/`°F` exclusion, IQR outlier detection, method-divergence warnings, and non-causation disclaimers.
  - `period_summary.py`: Reuses `compare_date_ranges()` to format weekly, monthly, and optional selected-range comparisons with readable narratives and explicit missing-period, small-sample, and zero-baseline handling.

### `ml_engine`
- Pure service and private-storage app (no database models or migrations):
  - `storage.py`: `PrivateModelStorage` rooted at `ML_MODELS_ROOT` (`HealthIQ/private_ml_models/`), outside `MEDIA_ROOT`, blocking URL exposure, path traversal, and symlinks; provides cross-platform atomic lockfile + in-process thread-lock helpers (`storage_file_lock`, `try_acquire_exclusive_lock`, stale lock detection/recovery).
  - `services/constants.py`: Supported unit-separated metric specs (`blood_pressure:systolic`, `blood_pressure:diastolic`, `heart_rate:value`, `blood_glucose:value`, `body_temperature:value:c`, `body_temperature:value:f`), minimum observation thresholds (`12` for Linear/IsolationForest, `20` for RandomForest), horizon bounds (`1–14` days), lifecycle statuses (`active`, `verified`, `retired`, `failed`), freshness thresholds (`30` days / `5` new observations), local resource limits (`5,000` observations, `30s` soft timeout), and non-clinical disclaimers.
  - `services/dataset.py`: Owner-scoped dataset extraction reusing `analytics_engine.services.records`, dropping non-finite/out-of-bounds/future rows, excluding `notes`/PII, and averaging exact duplicate timestamps to prevent split boundary leakage.
  - `services/features.py`: Strictly causal features (`days_since_start`, `gap_from_prev_days`, `hour_sin`, `hour_cos`, `lag_1`, `rolling_mean_3`) using `shift(1)` so target/future data never enters features.
  - `services/splitting.py`: Chronological train/test splitting enforcing `max(train_timestamps) < min(test_timestamps)` with no random shuffling.
  - `services/evaluation.py`: Holdout `MAE`, `RMSE`, `R²` (when `n_test >= 2` and target variance > 0), persistence and training-mean baseline comparisons with percentage deltas, evaluation date, model version, small-dataset and synthetic-benchmark warnings, empirical residual SD, and explicit non-production/non-clinical readiness flags.
  - `services/persistence.py`: Versioned `registry.json` (`schema_version: "2.0"`) + `joblib` + `metadata.json` persistence with metadata schema validation (blocking disallowed raw-data keys), compatibility checks, freshness checks, atomic fsynced writes, pre-promotion verification, safe rollback (`rollback_model_version`), controlled retirement (`retire_model_version`), failed/interrupted training attempt logs (`record_failed_training`), and SHA-256 + `salted_hmac` verification before `joblib.load()`, retaining up to 5 versions per metric and algorithm while preserving the active version.
  - `services/training.py`, `prediction.py`, `anomaly.py`, `charts.py`, `overview.py`: Lock-protected local `LinearRegression`, `RandomForestRegressor` (`n_jobs=1`), and `IsolationForest` (`n_jobs=1`) training; recursive multi-step forecasting with distinct status codes (`ok`, `insufficient_data`, `model_not_trained`, `model_retired`, `model_incompatible`, `artifact_rejected`, `model_load_failed`, `prediction_failed`); live owner-scoped holdout actual-vs-predicted computation (no raw data in artifacts); owner-scoped minimal `anomaly_history.json` persistence; and Plotly forecast + actual-vs-predicted chart serialization.

### `ai_engine`
- Deterministic, rule-based educational and local statistical insights app (**no external AI/LLM APIs**):
  - `models.py` & `migrations/0001_initial.py`: `HealthInsightRecord` storing minimal owner-scoped aggregate insight history (no raw health datasets, notes, or reports) with unique `(user, fingerprint)` constraint and composite indexes on `(user, status, -priority_score)` and `(user, metric_key, category)`. *(Migration generated; not auto-applied to `db.sqlite3`.)*
  - `forms.py`, `urls.py`, `views.py`: `/insights/` dashboard (syncs owner insights, filters by metric/category/status, sets `Cache-Control: private, no-store`), `POST /insights/<pk>/action/` (CSRF-protected owner-scoped `review`, `dismiss`, `reopen`), and `GET /insights/api/`.
  - `services/insights_engine.py`: Combines `analytics_engine` trends, `period_summary` comparisons, recording cadence, `correlations`, and `ml_engine` forecasts/outliers into deduplicated, transparently ranked, evidence-backed observations with explicit disclaimers and `sync_user_insights()` persistence preserving `reviewed`/`dismissed` user state.
  - `glossary.py` (Phase 6.1): 14 curated `MedicalTermExplanation` entries with `CLINICAL_CONTEXT_NOTICE`, authoritative URLs, and **no numeric reference ranges**. Includes separate entries for `Hemoglobin`, `HbA1C (hemoglobin A1C)`, `Blood glucose`, and `Estimated average glucose (eAG)`.
  - `terminology.py` (Phase 6.1): Case/whitespace-insensitive normalized lookup (`explain_medical_term`) with curated aliases and 100-character input cap.
  - `health_values.py` (Phase 6.2): Neutral explanations of loaded `HealthRecord` instances excluding private notes, record IDs, and user IDs.
  - `report_explanations.py` (Phase 6.3 / 6.4): Accepts `extracted_text` and optional `structured_rows`. Groups structured rows by `(glossary_term, normalized_test_name)` so distinct tests sharing a concept (e.g., Fasting vs. PP glucose) are explained independently without colliding. Rejects low-confidence/uncertain rows and unrecognized units without guessing values or ranges.

### `report_analyzer`
- Model: `HealthReport` with private storage (`PrivateReportStorage`), canonical extensions, format metadata, OCR review fields, raw OCR text, and structured JSON results.
- Signal (`signals.py`): `post_delete` receiver deletes the underlying private file when a `HealthReport` is deleted.
- Services (`report_analyzer/services/`):
  - `validation.py`: Streaming byte-size checks, magic-byte format detection, extension/content match enforcement, and dispatcher to structural validators.
  - `ocr.py`: Thread-safe singleton RapidOCR + ONNX Runtime engine using bundled local `.onnx` models, bounding-box row reconstruction, confidence tracking, and wall-clock timeouts.
  - `images.py`: Pillow `verify()` + `load()`, decompression-bomb guards, animated WEBP rejection, EXIF transpose, alpha flattening to white, and OCR invocation.
  - `pdf.py`: `mmap`-backed PyMuPDF validation, native selectable-text extraction first, per-page bounded DPI rendering (`<= 200 DPI`) and local OCR fallback for scanned/hybrid PDFs.
  - `documents.py`: ZIP-bomb, encryption, macro (`vbaProject.bin` / `macroEnabled`), and `defusedxml` XXE validation; `python-docx` paragraph/table extraction; `openpyxl` (`read_only=True, data_only=True`) cached-value extraction formatted with tabs (`\t`).
  - `table_extractor.py`: Deterministic structured lab row extractor supporting `\t`, `|`, wide-space, and inline space-separated rows, numbered prefixes, attached units (`5%`, `96.80mg/dL`), inequality/phrase reference ranges (`< 100`, `Less than 200`, `4.0% - 6.0%`), `H`/`L` flags, deduplication, and explicit `manual_review_required` flagging for unrecognized units (e.g., `7p/6`).
  - `processor.py`: Orchestrates format routing, saves `raw_ocr_text`, `extracted_text`, `structured_results`, `extraction_method`, `ocr_used`, `ocr_warning`, and `status`.
- `services/retention.py` and `management/commands/purge_expired_reports.py`: Optional age-based cleanup, disabled by default, dry-run supported, `PROCESSING` reports excluded, and destructive execution gated behind `--confirm` in production.

---

## 3. Report Upload, Local OCR & Processing Workflow

```mermaid
flowchart LR
    Upload["POST /health-reports/upload/"]
    Form["HealthReportUploadForm\n+ sanitize_original_filename"]
    Validate["validation.py\nMagic bytes + size + structure"]
    Save["Save HealthReport\nPrivateReportStorage\n<sha256(user_id)>/<uuid>.<ext>"]
    Proc["processor.py\nFormat Router"]
    PDF["pdf.py\nNative text -> OCR fallback"]
    IMG["images.py\nEXIF + alpha flatten -> OCR"]
    DOC["documents.py\nDOCX / XLSX (tab-separated)"]
    OCR["ocr.py\nRapidOCR + ONNX Runtime\n(Bundled local .onnx models)"]
    Rows["reconstruct_rows_from_tokens()\n(y-center grouping, left-to-right)"]
    Table["table_extractor.py\nStructuredLabRow list"]
    Persist["Persist status=PROCESSED\n(or FAILED with cleared text)"]

    Upload --> Form --> Validate --> Save --> Proc
    Proc -->|PDF| PDF
    Proc -->|JPG/PNG/WEBP| IMG
    Proc -->|DOCX/XLSX| DOC
    PDF -->|text-free page| OCR
    IMG --> OCR
    OCR --> Rows --> Table
    PDF -->|native text| Table
    DOC --> Table
    Table --> Persist
```

### Local OCR Spatial Reconstruction (`ocr.py`)
1. RapidOCR runs **fully offline** using `EngineType.ONNXRUNTIME` and three bundled models inside `venv/Lib/site-packages/rapidocr/models/`:
   - `PP-OCRv6_det_small.onnx` (text detection)
   - `ch_ppocr_mobile_v2.0_cls_mobile.onnx` (orientation classification)
   - `PP-OCRv6_rec_small.onnx` (text recognition)
2. Original detection order is preserved in `HealthReport.raw_ocr_text`.
3. Bounding boxes are normalized to `(x_min, y_min, x_max, y_max)`. Tokens are sorted vertically and grouped into rows using an averaged-height tolerance (`max(6.0, 0.65 * avg_h)`), then sorted left-to-right (`x_min`). Gaps wider than `max(12.0, 1.2 * median_height)` emit `\t` column separators; narrower gaps emit single spaces.
4. Per-line `min_confidence` and `avg_confidence` are computed. Any line below `0.80` (`LOW_OCR_CONFIDENCE_THRESHOLD`) triggers a `low_confidence` row status and `Manual review required`.

---

## 4. Database Relationships (Entity-Relationship Diagram)

```mermaid
erDiagram
    USER ||--o| HEALTH_PROFILE : "has one (OneToOne, CASCADE)"
    USER ||--o{ HEALTH_RECORD : "owns many (FK, CASCADE)"
    USER ||--o{ HEALTH_REPORT : "owns many (FK, CASCADE)"

    USER {
        int id PK
        string email UK
        string full_name
        string profile_photo
        datetime terms_accepted_at
        datetime privacy_accepted_at
    }

    HEALTH_PROFILE {
        int id PK
        int user_id FK "OneToOne"
        date date_of_birth
        string gender
        decimal height_cm
        decimal weight_kg
        string blood_group
        text allergies
        text medical_conditions
        text medications
        datetime created_at
        datetime updated_at
    }

    HEALTH_RECORD {
        int id PK
        int user_id FK
        string record_type
        datetime recorded_at
        smallint systolic "nullable"
        smallint diastolic "nullable"
        decimal measurement_value "nullable"
        string unit
        text notes
        datetime created_at
        datetime updated_at
    }

    HEALTH_REPORT {
        int id PK
        int user_id FK
        file file "PrivateReportStorage"
        string original_filename
        string source_format
        string content_type
        string status
        string extraction_method
        bool ocr_used
        string ocr_warning
        bool ocr_reviewed
        text raw_ocr_text
        text extracted_text
        text reviewed_text
        json structured_results
        int page_count "nullable"
        datetime uploaded_at
        datetime processed_at
    }
```

### Migrations (`report_analyzer/migrations/`)
- `0001_initial.py`: Initial `HealthReport` table.
- `0002_healthreport_content_type_and_more.py`: Added `source_format`, `content_type`, `extraction_method`, `ocr_used`, `ocr_warning`.
- `0003_healthreport_ocr_reviewed_healthreport_reviewed_text.py`: Added `ocr_reviewed`, `reviewed_text`.
- `0004_healthreport_raw_ocr_text_and_more.py`: Added `raw_ocr_text`, `structured_results`.

---

## 5. Request & Response Flow (Report Detail & Manual Review)

1. **`GET /health-reports/detail/<pk>/`**
   - Enforces `@login_required` and `get_object_or_404(HealthReport, pk=pk, user=request.user)`.
   - Cleans and deduplicates `report.structured_results` (or extracts rows from `effective_text` if absent) via `_clean_structured_rows()`.
   - Calls `explain_report_text(effective_text, ocr_used=report.ocr_used and not report.ocr_reviewed, structured_rows=structured_rows or None)`.
   - Renders `templates/report_analyzer/detail.html` with:
     - Report metadata and `ocr_status_label`
     - OCR uncertainty banner (when `ocr_used` or OCR failure warning)
     - Editable **Extracted Lab Results** table (`Test | Result | Unit | Reference Range | Review Status`)
     - Immutable **Original extracted text** (`<pre>`)
     - Raw text review `<textarea>` form
     - **Report Explanation** section with educational source links, unavailable page-provenance note, and disclaimer.
2. **`POST /health-reports/review-results/<pk>/`** (structured table edits)
   - Updates `structured_results`, `reviewed_text`, and sets `ocr_reviewed = True`.
   - **Never** modifies `raw_ocr_text`, `extracted_text`, or the original file in private storage.
3. **`POST /health-reports/review/<pk>/`** (raw text edits)
   - Validates `reviewed_text` (non-empty, NUL-stripped, `<= 5,000,000` chars).
   - Rebuilds `structured_results` from `reviewed_text`, sets `ocr_reviewed = True`, and preserves `raw_ocr_text` and `extracted_text`.
4. **`GET /health-reports/download/<pk>/`**
   - Streams the original file from `PrivateReportStorage` with `as_attachment=True`, sanitized `filename`, validated MIME type from `MIME_TYPES_BY_FORMAT`, and `X-Content-Type-Options: nosniff`.
5. **`POST /health-reports/delete/<pk>/`**
   - CSRF-protected, POST-only. Deletes the private file first (aborting DB deletion on `OSError`), then deletes the `HealthReport` row.

## 6. Personal Data Lifecycle

- `GET /accounts/settings/export/` returns an attachment-only schema-versioned JSON response scoped to `request.user`, with `no-store` cache headers. Export fields are explicitly selected; passwords/tokens, profile-photo bytes, private report files, OCR text, and structured OCR results are excluded.
- `GET /accounts/settings/delete/` displays confirmation only. `POST /accounts/settings/delete/` requires CSRF and the exact text `DELETE`; service-level user locking and ownership-scoped report selection prevent a client-supplied user identifier from changing the target. Private files are path-validated before removal.
- `purge_expired_reports --dry-run` reports eligible counts without deleting files or rows. Cleanup is disabled when `DJANGO_REPORT_RETENTION_DAYS` is zero, and actual deletion is an operator-triggered production-only command. No scheduler is configured.
- The filesystem and SQL transaction are not atomic together. A failure during deletion may leave the account/database intact after some already-removed files; no secure-erasure or backup-expiration guarantee is made.

## 7. Report Traceability and Review Reliability

- `structured_results` JSON rows include the extracted value/unit, original value/unit, review status, confidence label, uncertainty reason, source line, report date, and owner-private provenance metadata.
- PDF extraction associates native/OCR lines with PDF page numbers. Images associate OCR lines with image source `Image 1`. DOCX extraction associates text with paragraph or table/row/column metadata. XLSX extraction associates rows with worksheet names and cell references.
- Provenance is never invented: rows with unavailable source metadata explicitly carry `status=Unavailable`.
- Confidence labels are derived from explicit OCR scores and extraction ambiguity rules. Missing units, ambiguous values, malformed numbers, OCR low confidence and unrecognized units require manual review.
- Duplicate/conflict processing is post-extraction and non-destructive. It preserves all rows, compares name/unit/report-date pairs, and flags exact source duplicates, repeated values in different locations, and conflicting values.
- Reprocessing snapshots manual text/results before extraction and restores manual row values/`user_reviewed` status. Original extracted values/units and provenance remain available inside the row JSON.
- Synthetic DOCX and XLSX provenance tests verify paragraphs, tables, rows, columns, worksheet names, and cell references. Repeated identical source lines retain separate source-location entries instead of collapsing provenance.
- The report detail UI renders readable source details beside every structured row. PDF pages and image indices are shown when available; DOCX and XLSX structural locations are shown without direct navigation claims.

## 8. Analytics Performance and Scaling

- Analytics record queries are owner-scoped and return only chart-required columns through `values()`. Dashboard analytics reuse one normalized DataFrame for chart, insight, trend and comparison calculations.
- Custom period ranges are combined into one SQL query with owner/type/date filtering when the dashboard shares a prefetched range.
- Chart rolling averages use Pandas vectorized `Series.rolling()` instead of constructing and processing an additional trend DataFrame.
- Health-record list responses use Django `Paginator` with 25 rows per page and deterministic `recorded_at`, `created_at`, and `pk` ordering.
- `HealthRecord` includes owner/date and owner/type/date indexes for the primary analytics and list access patterns. Migration `0002_healthrecord_hr_user_recorded_idx_and_more.py` creates these indexes; it is not applied by test or verification commands.
- Analytics are not cached because invalidation across all health-record create/update/delete paths cannot guarantee privacy and freshness. Synthetic large-dataset tests verify one SQL query for a 1,000-row owner DataFrame and stable 25-row pagination.

## 9. Production Operations (Phase 12 Infrastructure Foundation)

- **Database:** `config/settings.py` defaults to SQLite for local dev and configures PostgreSQL (`django.db.backends.postgresql` via `psycopg`) when `DJANGO_DB_ENGINE=postgresql`, with mandatory credential/SSL/port validation.
- **Static & Private Storage:** `WhiteNoiseMiddleware` serves compressed static assets (`CompressedManifestStaticFilesStorage` in production). `PRIVATE_REPORTS_ROOT` and `ML_MODELS_ROOT` support VPS environment overrides (`DJANGO_PRIVATE_REPORTS_ROOT`, `DJANGO_ML_MODELS_ROOT`) and remain strictly separated from `STATIC_ROOT` and `MEDIA_ROOT`.
- **Health & Logging:** `GET /healthz/` probes database connectivity (`SELECT 1`) and essential private storage roots, returning only generic `{"status": "ok"}` (`200`) or `{"status": "degraded"}` (`503`) with `no-store`. Logging supports `DJANGO_LOG_FORMAT=text|json` with extended `RedactingFilter`.
- **VPS Templates & CI (No Docker):** `deploy/gunicorn.conf.py`, `deploy/nginx/healthiq.conf`, `deploy/systemd/healthiq-*.{service,timer}`, `HealthIQ/scripts/{backup,restore}_postgres.py`, and `.github/workflows/ci.yml`.
- **Status:** Prepared and unit-tested locally with synthetic data; not deployed to a live server.

## 10. Local Machine Learning Pipeline

- **Data Preparation & Training:** Authenticated users trigger training via `POST /ml/train/` (CSRF-protected). Each metric+unit series is cleaned, chronologically sorted, split without shuffling, fitted inside a `scikit-learn` `Pipeline` on `X_train` only, evaluated on `X_test` against naive baselines, and signed before persistence.
- **Inference & Dashboard Integration:** `GET /dashboard/` reuses the already-fetched `shared_dataframe` and reads local `metadata.json` files without adding SQL queries. `GET /ml/` and `/ml/predict/` load verified owner artifacts to emit clearly labeled experimental estimates; `GET /ml/anomalies/` returns explainable `IsolationForest` statistical outliers.
- **Account Deletion Cleanup:** `accounts.services.data_lifecycle.delete_user_account()` removes the user's `private_ml_models/<sha256(user_id)>` directory alongside reports and profile photos.
- **Limitations:** Forecasts and anomaly scores are experimental statistical summaries of personal logs only; they are not clinically validated and do not diagnose conditions or detect medical emergencies.

## 11. Personalized Intelligence & Explainable Insights Layer

- `GET /dashboard/` passes the already-fetched `shared_dataframe`, `health_insights`, `health_trends`, and `ml_overview` directly into `ai_engine.services.build_personalized_insights()`, keeping dashboard SQL queries unchanged at 5 and adding `Cache-Control: private, no-store` / `X-Content-Type-Options: nosniff`.
- `GET /insights/` synchronizes generated insights into owner-scoped `HealthInsightRecord` rows (preserving `reviewed`/`dismissed` status and incrementing `occurrence_count` on active re-observation).
- Account deletion cascades through `HealthInsightRecord.user` (`on_delete=models.CASCADE`), removing all persisted insight history alongside health records, reports, profile photos, and private ML storage.
- All correlation, comparison, ranking, and explanation logic executes locally without external APIs or clinical claims.
