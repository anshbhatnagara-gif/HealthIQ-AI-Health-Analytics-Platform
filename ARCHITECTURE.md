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
    AI["ai_engine\n(Curated Glossary & Rule-Based Explanations)"]
    DB[("SQLite\nHealthIQ/db.sqlite3")]
    PrivateFS[("PrivateReportStorage\nHealthIQ/private_report_uploads/")]
    MediaFS[("MEDIA_ROOT\nprofile_photos/")]

    Browser --> Urls
    Urls --> Accounts
    Urls --> Profiles
    Urls --> Records
    Urls --> Reports
    Accounts --> Analytics
    Records --> AI
    Reports --> AI
    Analytics --> Records
    Accounts --> DB
    Profiles --> DB
    Records --> DB
    Reports --> DB
    Reports --> PrivateFS
    Accounts --> MediaFS
```

### URL Routing (`config/urls.py`)
| Prefix | Target App | Purpose |
|---|---|---|
| `/admin/` | `django.contrib.admin` | Django admin site |
| `/accounts/login/`, `/accounts/signup/` | `allauth.account.views` | Custom-templated login & signup (`HealthIQSignupForm`) |
| `/accounts/` | `allauth.account.urls` | Verification, password reset/change endpoints |
| `/` | `accounts.urls` | `/dashboard/`, profile, edit profile, settings, logout, verification endpoints |
| `/health-profile/` | `health_profiles.urls` | Health profile view & edit |
| `/health-records/` | `health_records.urls` | Health record list, add, detail, edit, delete |
| `/health-reports/` | `report_analyzer.urls` | Upload, list, detail, review text, review results, download, delete |

---

## 2. Application Modules

### `accounts`
- Custom `User` model (`AUTH_USER_MODEL = 'accounts.User'`) authenticating by `email` (no `username` field).
- Stores `full_name`, `profile_photo` (`ImageField`), `terms_accepted_at`, `privacy_accepted_at`.
- `dashboard` view aggregates `analytics_engine` chart payloads, period insights, record totals, and owner-scoped `HealthReport` count.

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

### `ai_engine`
- Pure deterministic, rule-based educational service layer (**no external AI/LLM APIs**, no models):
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
