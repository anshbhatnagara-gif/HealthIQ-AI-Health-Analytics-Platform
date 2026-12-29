# HealthIQ — Features Status

This document distinguishes accurately between **implemented**, **partially implemented**, **deferred**, and **planned** functionality based on the actual codebase.

---

## Implemented Features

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
- **Automated Clinical Diagnosis / Classification:** Intentionally out of scope; HealthIQ never classifies measurements as normal/abnormal or offers medical advice.

---

## Future Roadmap

- Configure production SMTP email and, if required, PostgreSQL plus a managed WSGI/ASGI deployment.
- Move report OCR processing to an asynchronous background queue (e.g., Celery or Django Q).
- Expand the curated Phase 6.1 glossary with additional routine lab analytes (e.g., creatinine, TSH, CBC components).
- Add page-indexed extraction storage so report explanations can link directly to source page numbers.
- Optionally implement Google OAuth with environment-provided credentials.
- Add UI screenshots to `docs/screenshots/`.
