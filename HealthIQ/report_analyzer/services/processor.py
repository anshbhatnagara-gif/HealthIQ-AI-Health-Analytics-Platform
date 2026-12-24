from django.utils import timezone

from report_analyzer.models import HealthReport

from . import pdf as pdf_service
from .documents import extract_docx_text, extract_xlsx_text
from .images import extract_image_content
from .ocr import OcrUnavailableError
from .table_extractor import extract_structured_lab_results
from .validation import ReportProcessingError, detect_format_from_bytes


def _mark_report_failed(report: HealthReport, *, warning: str = '') -> None:
    report.status = HealthReport.Status.FAILED
    report.raw_ocr_text = ''
    report.extracted_text = ''
    report.reviewed_text = ''
    report.structured_results = []
    report.ocr_reviewed = False
    report.page_count = None
    report.extraction_method = ''
    report.ocr_used = False
    report.ocr_warning = warning[:255]
    report.processed_at = timezone.now()
    report.save(
        update_fields=(
            'status',
            'raw_ocr_text',
            'extracted_text',
            'reviewed_text',
            'structured_results',
            'ocr_reviewed',
            'page_count',
            'extraction_method',
            'ocr_used',
            'ocr_warning',
            'processed_at',
        )
    )


def process_health_report(report: HealthReport) -> None:
    """Extract text and structured lab rows from a saved report and persist state."""
    report.status = HealthReport.Status.PROCESSING
    report.raw_ocr_text = ''
    report.extracted_text = ''
    report.reviewed_text = ''
    report.structured_results = []
    report.ocr_reviewed = False
    report.page_count = None
    report.extraction_method = ''
    report.ocr_used = False
    report.ocr_warning = ''
    report.processed_at = None
    report.save(
        update_fields=(
            'status',
            'raw_ocr_text',
            'extracted_text',
            'reviewed_text',
            'structured_results',
            'ocr_reviewed',
            'page_count',
            'extraction_method',
            'ocr_used',
            'ocr_warning',
            'processed_at',
        )
    )

    raw_ocr_text = ''
    ocr_lines = ()
    try:
        file_path = report.file.path
        source_format = report.source_format or detect_format_from_bytes(file_path)

        if source_format == HealthReport.SourceFormat.PDF:
            pdf_result = pdf_service.extract_pdf_content(file_path)
            extracted_text = pdf_result.text
            page_count = pdf_result.page_count
            extraction_method = pdf_result.extraction_method
            ocr_used = pdf_result.ocr_used
            ocr_warning = pdf_result.ocr_warning
            raw_ocr_text = pdf_result.raw_ocr_text
            ocr_lines = pdf_result.ocr_lines
        elif source_format in {
            HealthReport.SourceFormat.JPG,
            HealthReport.SourceFormat.PNG,
            HealthReport.SourceFormat.WEBP,
        }:
            image_result = extract_image_content(
                file_path,
                expected_format=source_format,
            )
            extracted_text = image_result.text
            page_count = image_result.page_count
            ocr_warning = image_result.ocr_warning
            raw_ocr_text = image_result.raw_ocr_text
            ocr_lines = image_result.ocr_lines
            extraction_method = HealthReport.ExtractionMethod.IMAGE_OCR
            ocr_used = True
        elif source_format == HealthReport.SourceFormat.DOCX:
            extracted_text = extract_docx_text(file_path)
            page_count = None
            extraction_method = HealthReport.ExtractionMethod.DOCX_TEXT
            ocr_used = False
            ocr_warning = ''
        elif source_format == HealthReport.SourceFormat.XLSX:
            extracted_text = extract_xlsx_text(file_path)
            page_count = None
            extraction_method = HealthReport.ExtractionMethod.XLSX_CELLS
            ocr_used = False
            ocr_warning = ''
        else:
            raise ReportProcessingError('Unsupported report format.')
    except OcrUnavailableError as error:
        _mark_report_failed(report, warning=str(error))
        raise
    except ReportProcessingError as error:
        _mark_report_failed(report, warning=str(error))
        raise
    except Exception as error:
        _mark_report_failed(report)
        raise pdf_service.PdfProcessingError(
            'The report could not be processed. Please try another file.'
        ) from error
    except BaseException:
        _mark_report_failed(report)
        raise

    structured_results = extract_structured_lab_results(
        extracted_text,
        ocr_lines=ocr_lines or None,
        ocr_source=ocr_used,
    )
    if ocr_used and any(
        row.get('review_status') in {'low_confidence', 'manual_review_required'}
        for row in structured_results
    ):
        if 'manual review is required' not in ocr_warning.lower():
            ocr_warning = (
                f'{ocr_warning} Manual review is required for uncertain extracted rows.'
            ).strip()[:255]

    report.raw_ocr_text = raw_ocr_text
    report.extracted_text = extracted_text
    report.structured_results = structured_results
    report.page_count = page_count
    report.extraction_method = extraction_method
    report.ocr_used = ocr_used
    report.ocr_warning = ocr_warning[:255]
    report.processed_at = timezone.now()
    report.status = HealthReport.Status.PROCESSED
    report.save(
        update_fields=(
            'raw_ocr_text',
            'extracted_text',
            'structured_results',
            'page_count',
            'extraction_method',
            'ocr_used',
            'ocr_warning',
            'processed_at',
            'status',
        )
    )
