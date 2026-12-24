import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePath

from django.core.exceptions import ValidationError
from django.utils.text import get_valid_filename

from report_analyzer.constants import (
    FORMAT_BY_EXTENSION,
    MAX_UPLOAD_SIZE_BYTES,
    PDF_HEADER_WINDOW_BYTES,
    REPORT_FORMAT_SPECS,
)

_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024
_HEADER_PROBE_BYTES = max(PDF_HEADER_WINDOW_BYTES, 4096)
_OLE2_MAGIC = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'
_JPEG_MAGIC = b'\xff\xd8\xff'
_PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
_ZIP_MAGICS = (b'PK\x03\x04', b'PK\x05\x06', b'PK\x07\x08')


class ReportProcessingError(Exception):
    """Base error for safely handled report validation and extraction failures."""


class InvalidReportError(ReportProcessingError):
    """Raised when an uploaded report is empty, malformed, or unreadable."""


class UnsupportedFormatError(ReportProcessingError):
    """Raised when an uploaded report format or variant is unsupported."""


class ReportResourceLimitError(ReportProcessingError):
    """Raised when an uploaded report exceeds safe resource limits."""


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    source_format: str
    content_type: str
    canonical_extension: str
    original_filename: str
    size_bytes: int
    page_count: int | None = None


def sanitize_original_filename(filename: str) -> str:
    """Sanitize a user-supplied filename and ensure it uses an allowed extension."""
    basename = str(filename).replace('\\', '/').rsplit('/', 1)[-1]
    sanitized = get_valid_filename(basename).strip('.')
    if not sanitized:
        raise ValidationError(
            'Upload a supported report file (PDF, JPG, JPEG, PNG, WEBP, DOCX, or XLSX).'
        )

    suffix = PurePath(sanitized).suffix.lower()
    if suffix not in FORMAT_BY_EXTENSION:
        if suffix in {'.doc', '.docm', '.xls', '.xlsm'}:
            raise ValidationError(
                'Legacy or macro-enabled Office files (.doc, .docm, .xls, .xlsm) are not supported. Upload .docx or .xlsx instead.'
            )
        raise ValidationError(
            'Upload a file with a supported extension (.pdf, .jpg, .jpeg, .png, .webp, .docx, or .xlsx).'
        )

    if len(sanitized) > 255:
        stem = PurePath(sanitized).stem
        max_stem_len = max(1, 255 - len(suffix))
        sanitized = f'{stem[:max_stem_len]}{suffix}'
    return sanitized


def _read_header(source: bytes | memoryview | str | os.PathLike) -> tuple[bytes, int]:
    if isinstance(source, (bytes, memoryview)):
        size_bytes = len(source)
        return bytes(source[:_HEADER_PROBE_BYTES]), size_bytes

    path = os.fspath(source)
    size_bytes = os.path.getsize(path)
    with open(path, 'rb') as handle:
        header = handle.read(_HEADER_PROBE_BYTES)
    return header, size_bytes


def detect_format_from_bytes(
    source: bytes | memoryview | str | os.PathLike,
) -> str:
    """Detect one of the allowed report formats strictly from file signatures."""
    header, size_bytes = _read_header(source)
    if size_bytes == 0 or not header:
        raise InvalidReportError('The uploaded file is empty.')

    if header.startswith(_OLE2_MAGIC):
        raise UnsupportedFormatError(
            'Legacy Microsoft Office formats (.doc, .xls) are not supported. Upload .docx or .xlsx instead.'
        )
    if b'%PDF-' in header[:PDF_HEADER_WINDOW_BYTES]:
        return 'pdf'
    if header.startswith(_JPEG_MAGIC):
        return 'jpg'
    if header.startswith(_PNG_MAGIC):
        return 'png'
    if len(header) >= 12 and header[:4] == b'RIFF' and header[8:12] == b'WEBP':
        return 'webp'
    if header.startswith(_ZIP_MAGICS):
        if isinstance(source, (bytes, memoryview)):
            raise UnsupportedFormatError(
                'OOXML documents must be validated from a file path.'
            )
        from .documents import inspect_ooxml_zip_format

        return inspect_ooxml_zip_format(source)

    raise UnsupportedFormatError(
        'The file signature does not match a supported format (PDF, JPG/JPEG, PNG, WEBP, DOCX, or XLSX).'
    )


def _max_bytes_for_format(source_format: str) -> tuple[int, str]:
    if source_format == 'pdf':
        from . import pdf as pdf_service

        limit = pdf_service.MAX_PDF_SIZE_BYTES
        label = (
            f'{limit // (1024 * 1024)} MB'
            if limit == REPORT_FORMAT_SPECS['pdf'].max_size_bytes
            else REPORT_FORMAT_SPECS['pdf'].max_size_label
        )
        return limit, label
    spec = REPORT_FORMAT_SPECS[source_format]
    return spec.max_size_bytes, spec.max_size_label


def validate_report_path(
    path: str | os.PathLike,
    *,
    original_filename: str,
) -> ValidatedUpload:
    """Validate signature, extension match, size limits, and file structure."""
    suffix = PurePath(original_filename).suffix.lower()
    expected_format = FORMAT_BY_EXTENSION.get(suffix)
    if expected_format is None:
        raise UnsupportedFormatError(
            'Upload a file with a supported extension (.pdf, .jpg, .jpeg, .png, .webp, .docx, or .xlsx).'
        )

    size_bytes = os.path.getsize(path)
    if size_bytes == 0:
        raise InvalidReportError('The uploaded file is empty.')

    try:
        detected_format = detect_format_from_bytes(path)
    except zipfile.BadZipFile as error:
        raise InvalidReportError('The uploaded document is malformed or unreadable.') from error

    if detected_format != expected_format:
        detected_label = REPORT_FORMAT_SPECS[detected_format].label
        raise UnsupportedFormatError(
            f'The file contents ({detected_label}) do not match the {suffix} file extension.'
        )

    max_size_bytes, max_size_label = _max_bytes_for_format(detected_format)
    spec = REPORT_FORMAT_SPECS[detected_format]
    if size_bytes > max_size_bytes:
        raise ReportResourceLimitError(
            f'{spec.label} reports must be {max_size_label} or smaller.'
        )

    page_count: int | None = None
    if detected_format == 'pdf':
        from .pdf import _validate_pdf_path

        page_count = _validate_pdf_path(path)
    elif detected_format in {'jpg', 'png', 'webp'}:
        from .images import validate_image_file

        validate_image_file(path, expected_format=detected_format)
        page_count = 1
    elif detected_format in {'docx', 'xlsx'}:
        from .documents import validate_ooxml_file

        validate_ooxml_file(path, expected_format=detected_format)

    return ValidatedUpload(
        source_format=detected_format,
        content_type=spec.content_type,
        canonical_extension=spec.canonical_extension,
        original_filename=original_filename,
        size_bytes=size_bytes,
        page_count=page_count,
    )


def validate_report_upload(uploaded_file) -> ValidatedUpload:
    """Validate an UploadedFile safely without trusting extension, MIME, or reported size."""
    original_filename = sanitize_original_filename(uploaded_file.name)
    expected_format = FORMAT_BY_EXTENSION[PurePath(original_filename).suffix.lower()]
    spec = REPORT_FORMAT_SPECS[expected_format]
    max_size_bytes, max_size_label = _max_bytes_for_format(expected_format)

    if uploaded_file.size == 0:
        raise InvalidReportError('The uploaded file is empty.')
    if uploaded_file.size > max_size_bytes:
        raise ReportResourceLimitError(
            f'{spec.label} reports must be {max_size_label} or smaller.'
        )

    try:
        source_path = uploaded_file.temporary_file_path()
    except (AttributeError, NotImplementedError):
        source_path = None

    if source_path is not None:
        try:
            return validate_report_path(
                source_path,
                original_filename=original_filename,
            )
        except OSError as error:
            raise ReportProcessingError(
                'The uploaded file could not be validated.'
            ) from error

    uploaded_file.seek(0)
    stream_limit = min(MAX_UPLOAD_SIZE_BYTES, max_size_bytes)
    try:
        with tempfile.TemporaryDirectory(prefix='healthiq-upload-') as temp_dir:
            temp_path = Path(temp_dir) / f'upload{spec.canonical_extension}'
            total_bytes = 0
            with temp_path.open('wb') as temporary_file:
                while True:
                    chunk = uploaded_file.read(_UPLOAD_READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > stream_limit:
                        raise ReportResourceLimitError(
                            f'{spec.label} reports must be {max_size_label} or smaller.'
                        )
                    temporary_file.write(chunk)
            return validate_report_path(
                temp_path,
                original_filename=original_filename,
            )
    except OSError as error:
        raise ReportProcessingError(
            'The uploaded file could not be validated.'
        ) from error
    finally:
        uploaded_file.seek(0)
