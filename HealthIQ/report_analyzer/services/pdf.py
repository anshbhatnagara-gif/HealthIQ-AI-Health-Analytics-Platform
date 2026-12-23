import mmap
import os
import tempfile
from pathlib import Path

import pymupdf
from django.utils import timezone

from report_analyzer.constants import (
    MAX_EXTRACTED_TEXT_CHARACTERS,
    MAX_PDF_PAGE_COUNT,
    MAX_PDF_SIZE_BYTES,
    PDF_HEADER_WINDOW_BYTES,
)
from report_analyzer.models import HealthReport

_PDF_READ_CHUNK_BYTES = 1024 * 1024


class PdfProcessingError(Exception):
    """Base error for safely handled PDF validation and extraction failures."""


class InvalidPdfError(PdfProcessingError):
    """Raised when an upload is not a structurally valid PDF."""


class EncryptedPdfError(PdfProcessingError):
    """Raised when a PDF requires a password."""


class UnsupportedScannedPdfError(PdfProcessingError):
    """Raised when a PDF has no extractable text and OCR would be required."""


class PdfResourceLimitError(PdfProcessingError):
    """Raised when a PDF exceeds safe page or extracted-text limits."""


def _validate_signature(
    source: bytes | memoryview | str | os.PathLike,
) -> None:
    if isinstance(source, (bytes, memoryview)):
        if not source:
            raise InvalidPdfError('The uploaded PDF is empty.')
        if len(source) > MAX_PDF_SIZE_BYTES:
            raise InvalidPdfError('PDF reports must be 100 MB or smaller.')
        header = bytes(source[:PDF_HEADER_WINDOW_BYTES])
    else:
        path = os.fspath(source)
        if os.path.getsize(path) > MAX_PDF_SIZE_BYTES:
            raise InvalidPdfError('PDF reports must be 100 MB or smaller.')
        with open(path, 'rb') as uploaded_file:
            header = uploaded_file.read(PDF_HEADER_WINDOW_BYTES)
        if not header:
            raise InvalidPdfError('The uploaded PDF is empty.')

    if b'%PDF-' not in header:
        raise InvalidPdfError('The file does not have a valid PDF signature.')


def _open_pdf_document(
    source: bytes | memoryview | str | os.PathLike,
) -> pymupdf.Document:
    _validate_signature(source)
    try:
        if isinstance(source, (bytes, memoryview)):
            document = pymupdf.open(stream=source, filetype='pdf')
        else:
            document = pymupdf.open(os.fspath(source))
    except (
        pymupdf.FileDataError,
        pymupdf.EmptyFileError,
        RuntimeError,
        ValueError,
    ) as error:
        raise InvalidPdfError(
            'The PDF is malformed or cannot be opened.'
        ) from error

    try:
        if document.needs_pass:
            raise EncryptedPdfError('Password-protected PDFs are not supported.')
        if document.page_count < 1:
            raise InvalidPdfError('The PDF does not contain any pages.')
        if document.page_count > MAX_PDF_PAGE_COUNT:
            page_unit = 'page' if MAX_PDF_PAGE_COUNT == 1 else 'pages'
            raise PdfResourceLimitError(
                f'PDF reports must contain {MAX_PDF_PAGE_COUNT:,} '
                f'{page_unit} or fewer.'
            )
    except PdfProcessingError:
        document.close()
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        document.close()
        raise InvalidPdfError(
            'The PDF is malformed or cannot be opened.'
        ) from error
    except BaseException:
        document.close()
        raise
    return document


def validate_pdf_content(source: bytes | memoryview | str | os.PathLike) -> int:
    """Validate a PDF's signature, structure, encryption state and resource limits."""
    document = _open_pdf_document(source)
    try:
        return document.page_count
    finally:
        document.close()


def _validate_pdf_path(path: str | os.PathLike) -> int:
    if os.path.getsize(path) == 0:
        raise InvalidPdfError('The uploaded PDF is empty.')
    with open(path, 'rb') as pdf_file:
        with mmap.mmap(pdf_file.fileno(), 0, access=mmap.ACCESS_READ) as mapped_file:
            mapped_content = memoryview(mapped_file)
            try:
                return validate_pdf_content(mapped_content)
            finally:
                mapped_content.release()


def validate_pdf_upload(uploaded_file) -> int:
    """Validate an UploadedFile without loading large contents into memory."""
    if uploaded_file.size == 0:
        raise InvalidPdfError('The uploaded PDF is empty.')
    if uploaded_file.size > MAX_PDF_SIZE_BYTES:
        raise InvalidPdfError('PDF reports must be 100 MB or smaller.')

    try:
        source_path = uploaded_file.temporary_file_path()
    except (AttributeError, NotImplementedError):
        source_path = None

    if source_path is not None:
        try:
            return _validate_pdf_path(source_path)
        except OSError as error:
            raise PdfProcessingError(
                'The uploaded PDF could not be validated.'
            ) from error

    uploaded_file.seek(0)
    try:
        with tempfile.TemporaryDirectory(prefix='healthiq-pdf-') as temp_directory:
            temp_path = Path(temp_directory) / 'upload.pdf'
            total_bytes = 0
            with temp_path.open('wb') as temporary_file:
                while True:
                    chunk = uploaded_file.read(_PDF_READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_PDF_SIZE_BYTES:
                        raise InvalidPdfError(
                            'PDF reports must be 100 MB or smaller.'
                        )
                    temporary_file.write(chunk)
            return _validate_pdf_path(temp_path)
    except OSError as error:
        raise PdfProcessingError(
            'The uploaded PDF could not be validated.'
        ) from error
    finally:
        uploaded_file.seek(0)


def extract_pdf_text(source: bytes | str | os.PathLike) -> tuple[str, int]:
    """Extract selectable text within configured resource limits; never truncate."""
    document = _open_pdf_document(source)
    try:
        page_count = document.page_count
        page_texts = []
        total_characters = 0
        for page in document:
            page_text = page.get_text('text').replace('\x00', '').strip()
            if not page_text:
                continue
            additional_characters = len(page_text) + (2 if page_texts else 0)
            if (
                total_characters + additional_characters
                > MAX_EXTRACTED_TEXT_CHARACTERS
            ):
                raise PdfResourceLimitError(
                    'Extracted text exceeds the '
                    f'{MAX_EXTRACTED_TEXT_CHARACTERS:,}-character processing limit. '
                    'The text was not truncated.'
                )
            page_texts.append(page_text)
            total_characters += additional_characters
        extracted_text = '\n\n'.join(page_texts)
    except PdfProcessingError:
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfProcessingError(
            'Text could not be extracted from this PDF.'
        ) from error
    finally:
        document.close()

    if not extracted_text:
        raise UnsupportedScannedPdfError(
            'This PDF has no selectable text. Scanned PDFs are not supported; OCR is not available.'
        )
    return extracted_text, page_count


def process_health_report(report: HealthReport) -> None:
    """Extract a saved report and persist success or failure completion state."""
    report.status = HealthReport.Status.PROCESSING
    report.extracted_text = ''
    report.page_count = None
    report.processed_at = None
    report.save(
        update_fields=(
            'status',
            'extracted_text',
            'page_count',
            'processed_at',
        )
    )

    try:
        extracted_text, page_count = extract_pdf_text(report.file.path)
    except PdfProcessingError:
        _mark_report_failed(report)
        raise
    except Exception as error:
        _mark_report_failed(report)
        raise PdfProcessingError(
            'The PDF could not be processed. Please try another file.'
        ) from error
    except BaseException:
        _mark_report_failed(report)
        raise

    report.extracted_text = extracted_text
    report.page_count = page_count
    report.processed_at = timezone.now()
    report.status = HealthReport.Status.PROCESSED
    report.save(
        update_fields=(
            'extracted_text',
            'page_count',
            'processed_at',
            'status',
        )
    )


def _mark_report_failed(report: HealthReport) -> None:
    report.status = HealthReport.Status.FAILED
    report.extracted_text = ''
    report.page_count = None
    report.processed_at = timezone.now()
    report.save(
        update_fields=(
            'status',
            'extracted_text',
            'page_count',
            'processed_at',
        )
    )
