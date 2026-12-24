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

- `DJANGO_SECRET_KEY` is required via environment variable; startup fails immediately (`RuntimeError`) if unset.
- When `DJANGO_DEBUG=false`, `DJANGO_ALLOWED_HOSTS` must be explicitly configured (wildcards `*` are rejected), and `SESSION_COOKIE_SECURE` / `CSRF_COOKIE_SECURE` are automatically enabled.
- Optional HSTS and SSL redirect flags are read from environment variables (`DJANGO_SECURE_SSL_REDIRECT`, `DJANGO_SECURE_HSTS_SECONDS`, `DJANGO_SECURE_HSTS_INCLUDE_SUBDOMAINS`, `DJANGO_SECURE_HSTS_PRELOAD`).
- `.gitignore` excludes `.env`, `.env.*`, `*.sqlite3`, `*.sqlite3-journal`, `HealthIQ/private_report_uploads/`, `media/`, `uploads/`, and `venv/`.
- `.env.example` contains placeholder variable names only — never real keys or credentials.

---

## 6. Known Security & Operational Limitations

- **Profile Photos in `MEDIA_ROOT`:** Unlike medical reports, `User.profile_photo` uses Django's default `MEDIA_ROOT` (served via `static()` when `DEBUG=True`). Do not upload sensitive medical documents as profile photos.
- **Synchronous OCR & Thread Timeouts:** A hung native ONNX C++ inference call stops waiting at `OcrTimeoutError`, though Python cannot forcibly terminate the underlying worker thread.
- **Development Defaults:** `DEBUG` defaults to `True` if `DJANGO_DEBUG` is unset, `DATABASES` uses SQLite, and email uses `console.EmailBackend`. Production deployments must set `DJANGO_DEBUG=false`, explicit `DJANGO_ALLOWED_HOSTS`, HTTPS, HSTS, a real SMTP backend, and a production WSGI/ASGI server behind a reverse proxy.
- **Plotly CDN:** The analytics dashboard loads `plotly-4.1.1.min.js` from `cdn.plot.ly` (without SRI hash currently). Self-hosting Plotly is recommended for strict offline or CSP environments.
- **No Automatic Malware Scanning:** HealthIQ performs format/structural validation and avoids executing uploaded content, but does not integrate an antivirus engine (e.g., ClamAV).
