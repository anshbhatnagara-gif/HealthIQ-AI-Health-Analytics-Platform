import math
import mmap
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image

from report_analyzer.constants import (
    MAX_EXTRACTED_TEXT_CHARACTERS,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_WIDTH,
    MAX_OCR_PAGE_COUNT,
    MAX_PDF_PAGE_COUNT,
    MAX_PDF_SIZE_BYTES,
    OCR_PAGE_TIMEOUT_SECONDS,
    OCR_RENDER_DPI,
    OCR_TOTAL_TIMEOUT_SECONDS,
    PDF_HEADER_WINDOW_BYTES,
)
from report_analyzer.models import HealthReport

from .ocr import OcrLine, OcrResult, ocr_pil_image_with_metadata
from .validation import (
    InvalidReportError,
    ReportProcessingError,
    ReportResourceLimitError,
)

_PDF_READ_CHUNK_BYTES = 1024 * 1024


class PdfProcessingError(ReportProcessingError):
    """Base error for safely handled PDF validation and extraction failures."""


class InvalidPdfError(PdfProcessingError, InvalidReportError):
    """Raised when an upload is not a structurally valid PDF."""


class EncryptedPdfError(PdfProcessingError):
    """Raised when a PDF requires a password."""


class UnsupportedScannedPdfError(PdfProcessingError):
    """Raised when a PDF yields no readable text after native and OCR checks."""


class PdfResourceLimitError(PdfProcessingError, ReportResourceLimitError):
    """Raised when a PDF exceeds safe page, OCR, or extracted-text limits."""


@dataclass(frozen=True, slots=True)
class PdfExtractionResult:
    text: str
    page_count: int
    extraction_method: str
    ocr_used: bool
    ocr_warning: str
    raw_ocr_text: str = ''
    ocr_lines: tuple[OcrLine, ...] = ()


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


def _safe_render_dpi(page: pymupdf.Page) -> int:
    rect = page.rect
    width_pt = max(float(rect.width), 1.0)
    height_pt = max(float(rect.height), 1.0)
    max_scale_x = MAX_IMAGE_WIDTH / (width_pt / 72.0)
    max_scale_y = MAX_IMAGE_HEIGHT / (height_pt / 72.0)
    max_scale_area = math.sqrt(
        MAX_IMAGE_PIXELS / ((width_pt / 72.0) * (height_pt / 72.0))
    )
    bounded_dpi = int(min(OCR_RENDER_DPI, max_scale_x, max_scale_y, max_scale_area))
    return max(72, bounded_dpi)


def _ocr_pdf_page(
    page: pymupdf.Page,
    *,
    timeout_seconds: int,
) -> OcrResult:
    dpi = _safe_render_dpi(page)
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    try:
        if (
            pixmap.width > MAX_IMAGE_WIDTH
            or pixmap.height > MAX_IMAGE_HEIGHT
            or pixmap.width * pixmap.height > MAX_IMAGE_PIXELS
        ):
            raise PdfResourceLimitError(
                'Rendered PDF page dimensions exceed safe OCR limits.'
            )
        image = Image.frombytes(
            'RGB',
            [pixmap.width, pixmap.height],
            bytes(pixmap.samples),
        )
    finally:
        pixmap = None

    try:
        return ocr_pil_image_with_metadata(image, timeout_seconds=timeout_seconds)
    finally:
        image.close()


def _extract_pdf_internal(
    source: bytes | memoryview | str | os.PathLike,
) -> PdfExtractionResult:
    if not isinstance(source, (bytes, memoryview)):
        path = os.fspath(source)
        if os.path.getsize(path) == 0:
            raise InvalidPdfError('The uploaded PDF is empty.')
        with open(path, 'rb') as pdf_file:
            with mmap.mmap(pdf_file.fileno(), 0, access=mmap.ACCESS_READ) as mapped_file:
                mapped_content = memoryview(mapped_file)
                try:
                    return _extract_pdf_internal(mapped_content)
                finally:
                    mapped_content.release()

    document = _open_pdf_document(source)
    try:
        page_count = document.page_count
        page_texts: list[str] = []
        total_characters = 0
        native_pages = 0
        ocr_pages_attempted = 0
        ocr_page_numbers: list[int] = []
        raw_ocr_chunks: list[str] = []
        collected_ocr_lines: list[OcrLine] = []
        low_confidence_ocr = False
        ocr_started_at: float | None = None

        for page_index, page in enumerate(document, start=1):
            page_text = page.get_text('text').replace('\x00', '').strip()
            if page_text:
                native_pages += 1
                for native_line in page_text.splitlines():
                    stripped_native = native_line.strip()
                    if stripped_native:
                        collected_ocr_lines.append(
                            OcrLine(
                                text=stripped_native,
                                tokens=(),
                                min_confidence=None,
                                avg_confidence=None,
                                low_confidence=False,
                                page_number=page_index,
                                source_identifier=f'PDF page {page_index}',
                            )
                        )
            else:
                ocr_pages_attempted += 1
                if ocr_pages_attempted > MAX_OCR_PAGE_COUNT:
                    raise PdfResourceLimitError(
                        f'PDF local OCR is limited to {MAX_OCR_PAGE_COUNT} '
                        'scanned pages or fewer.'
                    )
                if ocr_started_at is None:
                    ocr_started_at = time.monotonic()
                elapsed = time.monotonic() - ocr_started_at
                remaining = OCR_TOTAL_TIMEOUT_SECONDS - elapsed
                if remaining <= 0:
                    raise PdfProcessingError(
                        'Local OCR timed out before completing all scanned PDF pages.'
                    )
                page_timeout = max(
                    1,
                    min(OCR_PAGE_TIMEOUT_SECONDS, int(math.ceil(remaining))),
                )
                ocr_result = _ocr_pdf_page(page, timeout_seconds=page_timeout)
                page_text = ocr_result.text
                if page_text:
                    ocr_page_numbers.append(page_index)
                    if ocr_result.raw_text:
                        raw_ocr_chunks.append(ocr_result.raw_text)
                    if ocr_result.lines:
                        collected_ocr_lines.extend(ocr_result.lines)
                    else:
                        for ocr_line in page_text.splitlines():
                            stripped_ocr = ocr_line.strip()
                            if stripped_ocr:
                                collected_ocr_lines.append(
                                    OcrLine(
                                        text=stripped_ocr,
                                        tokens=(),
                                        min_confidence=ocr_result.min_confidence,
                                        avg_confidence=ocr_result.avg_confidence,
                                        low_confidence=ocr_result.low_confidence,
                                        page_number=page_index,
                                        source_identifier=f'PDF page {page_index}',
                                    )
                                )
                    if ocr_result.low_confidence:
                        low_confidence_ocr = True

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
    except (PdfProcessingError, ReportProcessingError):
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfProcessingError(
            'Text could not be extracted from this PDF.'
        ) from error
    finally:
        document.close()

    if not extracted_text:
        raise UnsupportedScannedPdfError(
            'No readable text could be extracted from this PDF.'
        )

    ocr_used = bool(ocr_page_numbers)
    if ocr_used and native_pages > 0:
        extraction_method = HealthReport.ExtractionMethod.PDF_HYBRID
    elif ocr_used:
        extraction_method = HealthReport.ExtractionMethod.PDF_OCR
    else:
        extraction_method = HealthReport.ExtractionMethod.PDF_TEXT

    ocr_warning = ''
    if ocr_used:
        page_list = ', '.join(str(num) for num in ocr_page_numbers[:10])
        if len(ocr_page_numbers) > 10:
            page_list = f'{page_list}, ...'
        page_label = 'page' if len(ocr_page_numbers) == 1 else 'pages'
        confidence_note = (
            ' Low-confidence text detected; manual review is required.'
            if low_confidence_ocr
            else ''
        )
        ocr_warning = (
            f'Local OCR (RapidOCR) was used on scanned {page_label} {page_list}. '
            'OCR may misread digits, decimals, or units; verify values against the original PDF.'
            f'{confidence_note}'
        )

    return PdfExtractionResult(
        text=extracted_text,
        page_count=page_count,
        extraction_method=extraction_method,
        ocr_used=ocr_used,
        ocr_warning=ocr_warning,
        raw_ocr_text='\n\n'.join(raw_ocr_chunks),
        ocr_lines=tuple(collected_ocr_lines),
    )


def extract_pdf_text(source: bytes | str | os.PathLike) -> tuple[str, int]:
    """Extract PDF text (native first, local OCR fallback) within resource limits."""
    result = _extract_pdf_internal(source)
    return result.text, result.page_count


_ORIGINAL_EXTRACT_PDF_TEXT = extract_pdf_text


def extract_pdf_content(source: bytes | str | os.PathLike) -> PdfExtractionResult:
    """Extract PDF text and metadata, respecting patches to extract_pdf_text."""
    if extract_pdf_text is not _ORIGINAL_EXTRACT_PDF_TEXT:
        text, page_count = extract_pdf_text(source)
        return PdfExtractionResult(
            text=text,
            page_count=page_count,
            extraction_method=HealthReport.ExtractionMethod.PDF_TEXT,
            ocr_used=False,
            ocr_warning='',
        )
    return _extract_pdf_internal(source)


def process_health_report(report: HealthReport) -> None:
    """Delegate report processing to the unified multi-format processor."""
    from .processor import process_health_report as process_report

    process_report(report)
