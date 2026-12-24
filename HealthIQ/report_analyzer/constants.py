from dataclasses import dataclass

MAX_PDF_SIZE_BYTES = 100 * 1024 * 1024
MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024
MAX_DOCX_SIZE_BYTES = 25 * 1024 * 1024
MAX_XLSX_SIZE_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_SIZE_BYTES = max(
    MAX_PDF_SIZE_BYTES,
    MAX_IMAGE_SIZE_BYTES,
    MAX_DOCX_SIZE_BYTES,
    MAX_XLSX_SIZE_BYTES,
)

PDF_HEADER_WINDOW_BYTES = 1024
MAX_PDF_PAGE_COUNT = 500
MAX_OCR_PAGE_COUNT = 25
OCR_RENDER_DPI = 200
OCR_PAGE_TIMEOUT_SECONDS = 15
OCR_TOTAL_TIMEOUT_SECONDS = 90

MAX_IMAGE_WIDTH = 8000
MAX_IMAGE_HEIGHT = 8000
MAX_IMAGE_PIXELS = 40_000_000
MIN_IMAGE_DIMENSION = 16

MAX_ZIP_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_ZIP_ENTRIES = 1000
MAX_ZIP_COMPRESSION_RATIO = 100
MAX_XML_ENTRY_BYTES = 20 * 1024 * 1024

MAX_DOCX_PARAGRAPHS = 50_000
MAX_DOCX_TABLES = 1000

MAX_XLSX_SHEETS = 20
MAX_XLSX_ROWS_PER_SHEET = 10_000
MAX_XLSX_COLS_PER_ROW = 100
MAX_XLSX_CELLS = 100_000

MAX_EXTRACTED_TEXT_CHARACTERS = 5_000_000


@dataclass(frozen=True, slots=True)
class ReportFormatSpec:
    code: str
    label: str
    canonical_extension: str
    accepted_extensions: tuple[str, ...]
    content_type: str
    max_size_bytes: int
    max_size_label: str


REPORT_FORMAT_SPECS: dict[str, ReportFormatSpec] = {
    'pdf': ReportFormatSpec(
        code='pdf',
        label='PDF',
        canonical_extension='.pdf',
        accepted_extensions=('.pdf',),
        content_type='application/pdf',
        max_size_bytes=MAX_PDF_SIZE_BYTES,
        max_size_label='100 MB',
    ),
    'jpg': ReportFormatSpec(
        code='jpg',
        label='JPEG Image',
        canonical_extension='.jpg',
        accepted_extensions=('.jpg', '.jpeg'),
        content_type='image/jpeg',
        max_size_bytes=MAX_IMAGE_SIZE_BYTES,
        max_size_label='20 MB',
    ),
    'png': ReportFormatSpec(
        code='png',
        label='PNG Image',
        canonical_extension='.png',
        accepted_extensions=('.png',),
        content_type='image/png',
        max_size_bytes=MAX_IMAGE_SIZE_BYTES,
        max_size_label='20 MB',
    ),
    'webp': ReportFormatSpec(
        code='webp',
        label='WEBP Image',
        canonical_extension='.webp',
        accepted_extensions=('.webp',),
        content_type='image/webp',
        max_size_bytes=MAX_IMAGE_SIZE_BYTES,
        max_size_label='20 MB',
    ),
    'docx': ReportFormatSpec(
        code='docx',
        label='Word Document (DOCX)',
        canonical_extension='.docx',
        accepted_extensions=('.docx',),
        content_type=(
            'application/vnd.openxmlformats-officedocument.'
            'wordprocessingml.document'
        ),
        max_size_bytes=MAX_DOCX_SIZE_BYTES,
        max_size_label='25 MB',
    ),
    'xlsx': ReportFormatSpec(
        code='xlsx',
        label='Excel Workbook (XLSX)',
        canonical_extension='.xlsx',
        accepted_extensions=('.xlsx',),
        content_type=(
            'application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.sheet'
        ),
        max_size_bytes=MAX_XLSX_SIZE_BYTES,
        max_size_label='25 MB',
    ),
}

FORMAT_BY_EXTENSION: dict[str, str] = {
    extension: spec.code
    for spec in REPORT_FORMAT_SPECS.values()
    for extension in spec.accepted_extensions
}

CANONICAL_EXTENSIONS_BY_FORMAT: dict[str, str] = {
    spec.code: spec.canonical_extension
    for spec in REPORT_FORMAT_SPECS.values()
}

MIME_TYPES_BY_FORMAT: dict[str, str] = {
    spec.code: spec.content_type
    for spec in REPORT_FORMAT_SPECS.values()
}

SUPPORTED_FILE_ACCEPT = ','.join(
    [
        *(ext for spec in REPORT_FORMAT_SPECS.values() for ext in spec.accepted_extensions),
        *(spec.content_type for spec in REPORT_FORMAT_SPECS.values()),
    ]
)
