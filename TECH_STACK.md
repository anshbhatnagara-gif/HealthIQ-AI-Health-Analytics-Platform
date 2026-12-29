# HealthIQ — Technology Stack

This document lists the verified runtime versions, libraries from `HealthIQ/requirements.txt`, and frontend/OCR technologies used by HealthIQ.

---

## Core Runtime & Framework

| Technology | Version | Role in HealthIQ |
|---|---|---|
| **Python** | `3.13.14` | Project virtual environment runtime (`HealthIQ/venv/`) |
| **Django** | `6.1.4` | Web framework, ORM, auth/CSRF middleware, templates, migrations, test runner |
| **django-allauth[socialaccount]** | `65.23.2` | Email-based registration, mandatory email verification, password reset/change *(Google provider installed in `INSTALLED_APPS`, OAuth deferred)* |
| **SQLite** | Built-in (`db.sqlite3`) | Local relational database with `CheckConstraint` validation |
| **asgiref** | `3.14.0` | ASGI/async support dependency of Django |
| **sqlparse** | `0.6.1` | SQL parsing dependency of Django |
| **tzdata** | `2026.6` | IANA timezone database support on Windows |

---

## Local OCR & Document Processing

HealthIQ performs all OCR and document parsing **locally on-device** with zero external APIs and zero Tesseract executable dependency.

| Library | Version | Actual Purpose |
|---|---|---|
| **rapidocr** | `3.10.1` | Local OCR pipeline bundling ONNX models (`PP-OCRv6_det_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx`, `PP-OCRv6_rec_small.onnx`) |
| **onnxruntime** | `1.32.0` | Executes bundled RapidOCR `.onnx` models locally on CPU (`CPUExecutionProvider`) |
| **opencv-python-headless** | `5.1.0.95` | Image array backend required by RapidOCR |
| **pyclipper** | `1.4.0` | Polygon clipping dependency of RapidOCR text detection |
| **shapely** | `2.2.0` | Geometric bounding-box operations dependency of RapidOCR |
| **omegaconf** | `2.4.0` | Configuration loader dependency of RapidOCR |
| **pyyaml** | `6.0.5` | YAML config dependency of RapidOCR / OmegaConf |
| **colorlog** | `6.12.0` | Logging dependency of RapidOCR |
| **tqdm** | `4.70.2` | Progress utility dependency of RapidOCR |
| **six** | `1.17.0` | Compatibility dependency of RapidOCR ecosystem |
| **pillow** | `13.0.0` | Profile photo validation; report image `verify()`/`load()`, decompression-bomb checks, animated WEBP detection, EXIF orientation normalization, and alpha-to-white flattening |
| **pymupdf** | `2.3` | PDF structural validation, encryption detection, native text extraction, and bounded DPI page rendering (`get_pixmap`) for scanned/hybrid PDF OCR |
| **python-docx** | `1.2.0` | Extracts paragraphs and table cells from validated `.docx` archives |
| **openpyxl** | `3.1.5` | Read-only cached-value extraction (`read_only=True, data_only=True`) from validated `.xlsx` workbooks without evaluating formulas |
| **defusedxml** | `0.7.1` | Safe XML parsing for OOXML `[Content_Types].xml`, `.xml`, and `.rels` entries to defend against XXE and XML bombs |

---

## Analytics, Data & Visualization

| Library | Version | Actual Purpose |
|---|---|---|
| **pandas** | `3.1.2` | Time-series DataFrames, timezone-localized filtering, period grouping, and metric summaries in `analytics_engine` |
| **numpy** | `2.5.5` | Numerical array backing for `pandas` and RapidOCR image inputs |
| **plotly** | `7.2.0` | Builds interactive chart JSON payloads (`data`, `layout`, `config`) in `analytics_engine/services/charts.py` |
| **narwhals** | `2.31.0` | DataFrame compatibility dependency of Plotly |
| **python-dateutil** | `4.0.0` | Date/time parsing dependency of `pandas` |

---

## Frontend Technologies

- **Django Templates (`templates/`):** Server-rendered HTML with automatic context escaping and CSRF tokens.
- **CSS (`static/css/auth.css`):** Custom responsive stylesheet covering authentication cards, dashboard layout, health records, and report review tables (`.report-results-table`, `.report-ocr-warning`, `.report-review-section`).
- **Vanilla JavaScript (`static/js/`):**
  - `auth.js`: Auth form helpers.
  - `health_records.js`: Dynamic form field toggling by record type.
  - `analytics_dashboard.js`: Reads `json_script` payloads and renders interactive Plotly charts.

## Production Operations

- Django console logging with a credential-label redaction filter.
- `GET /healthz/` minimal database readiness endpoint.
- Generic custom 400/403/404/500 templates.
- WSGI (`config.wsgi:application`) and ASGI (`config.asgi:application`) entry points.
- Provider-neutral static collection and reverse-proxy guidance in [DEPLOYMENT.md](DEPLOYMENT.md).
- **Local Plotly.js Bundle:** Plotly.js is supplied from the installed Python package's `package_data` directory and collected as a same-origin static asset. No external Plotly CDN is required.

---

## Additional Environment / Transitive Packages in `requirements.txt`

These packages are pinned in `HealthIQ/requirements.txt` as transitive dependencies or pre-installed environment libraries, and are **not** directly imported by HealthIQ's current runtime views:

- **Testing:** `pytest` (`9.2.0`), `iniconfig` (`2.3.1`), `pluggy` (`1.7.0`), `pygments` (`2.21.0`), `colorama` (`0.4.6`)
- **PyMuPDF extras:** `pymupdf-layout` (`2.3`), `pymupdf4llm` (`2.3`), `tabulate` (`0.10.0`), `networkx` (`3.7`), `psutil` (`7.2.2`)
- **ONNX Runtime / serialization:** `flatbuffers` (`26.12.11`), `protobuf` (`7.37.1`), `packaging` (`26.4`)
- **Scientific / ML packages (not yet used in active app logic):** `scikit-learn` (`1.10.0`), `scipy` (`1.18.1`), `joblib` (`1.6.0`), `cloudpickle` (`3.1.3`), `threadpoolctl` (`3.8.0`)

---

## Why Tesseract Is Not Used

Earlier prototyping referenced `pytesseract`, which required a separate system-level Tesseract binary on Windows. HealthIQ replaced that dependency with **RapidOCR + ONNX Runtime**, bundling all `.onnx` model weights directly inside the Python virtual environment for self-contained offline OCR.
