import pymupdf
from django.utils import timezone

from report_analyzer.constants import MAX_PDF_SIZE_BYTES, PDF_HEADER_WINDOW_BYTES
from report_analyzer.models import HealthReport


class PdfProcessingError(Exception):
    """Base error for safely handled PDF validation and extraction failures."""


class InvalidPdfError(PdfProcessingError):
    """Raised when an upload is not a structurally valid PDF."""


class EncryptedPdfError(PdfProcessingError):
    """Raised when a PDF requires a password."""


class UnsupportedScannedPdfError(PdfProcessingError):
    """Raised when a PDF has no extractable text and OCR would be required."""


def _open_pdf_document(content: bytes) -> pymupdf.Document:
    if not content:
        raise InvalidPdfError('The uploaded PDF is empty.')
    if len(content) > MAX_PDF_SIZE_BYTES:
        raise InvalidPdfError('PDF reports must be 100 MB or smaller.')
    if b'%PDF-' not in content[:PDF_HEADER_WINDOW_BYTES]:
        raise InvalidPdfError('The file does not have a valid PDF signature.')

    try:
        document = pymupdf.open(stream=content, filetype='pdf')
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as error:
        raise InvalidPdfError('The PDF is malformed or cannot be opened.') from error

    try:
        if document.needs_pass:
            raise EncryptedPdfError('Password-protected PDFs are not supported.')
        if document.page_count < 1:
            raise InvalidPdfError('The PDF does not contain any pages.')
    except PdfProcessingError:
        document.close()
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        document.close()
        raise InvalidPdfError('The PDF is malformed or cannot be opened.') from error
    return document


def validate_pdf_content(content: bytes) -> int:
    """Validate a PDF's signature, structure, encryption state and page count."""
    document = _open_pdf_document(content)
    try:
        return document.page_count
    finally:
        document.close()


def extract_pdf_text(content: bytes) -> tuple[str, int]:
    """Extract selectable text without executing PDF actions or invoking OCR."""
    document = _open_pdf_document(content)
    try:
        page_count = document.page_count
        page_texts = (
            page.get_text('text').replace('\x00', '').strip()
            for page in document
        )
        extracted_text = '\n\n'.join(text for text in page_texts if text)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfProcessingError('Text could not be extracted from this PDF.') from error
    finally:
        document.close()

    if not extracted_text:
        raise UnsupportedScannedPdfError(
            'This PDF has no selectable text. Scanned PDFs are not supported; OCR is not available.'
        )
    return extracted_text, page_count


def process_health_report(report: HealthReport) -> None:
    """Extract a saved report and persist its processing status and safe metadata."""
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
        with report.file.open('rb') as uploaded_file:
            content = uploaded_file.read(MAX_PDF_SIZE_BYTES + 1)
        extracted_text, page_count = extract_pdf_text(content)
    except PdfProcessingError:
        _mark_report_failed(report)
        raise
    except OSError as error:
        _mark_report_failed(report)
        raise PdfProcessingError(
            'The PDF could not be read from private storage.'
        ) from error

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
    report.processed_at = None
    report.save(
        update_fields=(
            'status',
            'extracted_text',
            'page_count',
            'processed_at',
        )
    )
