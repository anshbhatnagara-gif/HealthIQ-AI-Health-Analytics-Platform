import hashlib
import uuid

from django.conf import settings
from django.db import models

from .constants import CANONICAL_EXTENSIONS_BY_FORMAT
from .storage import PrivateReportStorage

private_report_storage = PrivateReportStorage()


def report_upload_path(instance, _filename):
    user_directory = hashlib.sha256(str(instance.user_id).encode('utf-8')).hexdigest()
    extension = CANONICAL_EXTENSIONS_BY_FORMAT.get(instance.source_format, '.bin')
    return f'{user_directory}/{uuid.uuid4().hex}{extension}'


class HealthReport(models.Model):
    class Status(models.TextChoices):
        UPLOADED = 'uploaded', 'Uploaded'
        PROCESSING = 'processing', 'Processing'
        PROCESSED = 'processed', 'Processed'
        FAILED = 'failed', 'Failed'

    class SourceFormat(models.TextChoices):
        PDF = 'pdf', 'PDF'
        JPG = 'jpg', 'JPEG Image'
        PNG = 'png', 'PNG Image'
        WEBP = 'webp', 'WEBP Image'
        DOCX = 'docx', 'Word Document (DOCX)'
        XLSX = 'xlsx', 'Excel Workbook (XLSX)'

    class ExtractionMethod(models.TextChoices):
        PDF_TEXT = 'pdf_text', 'PDF Native Text'
        PDF_OCR = 'pdf_ocr', 'PDF Local OCR'
        PDF_HYBRID = 'pdf_hybrid', 'PDF Native Text + Local OCR'
        IMAGE_OCR = 'image_ocr', 'Image Local OCR'
        DOCX_TEXT = 'docx_text', 'DOCX Document Text'
        XLSX_CELLS = 'xlsx_cells', 'XLSX Cached Cell Values'

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='health_reports',
    )
    file = models.FileField(
        storage=private_report_storage,
        upload_to=report_upload_path,
        max_length=255,
    )
    original_filename = models.CharField(max_length=255)
    source_format = models.CharField(
        max_length=16,
        choices=SourceFormat.choices,
        default=SourceFormat.PDF,
    )
    content_type = models.CharField(
        max_length=128,
        default='application/pdf',
    )
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.UPLOADED,
    )
    extraction_method = models.CharField(
        max_length=24,
        choices=ExtractionMethod.choices,
        blank=True,
    )
    ocr_used = models.BooleanField(default=False)
    ocr_warning = models.CharField(max_length=255, blank=True)
    ocr_reviewed = models.BooleanField(default=False)
    raw_ocr_text = models.TextField(blank=True)
    extracted_text = models.TextField(blank=True)
    reviewed_text = models.TextField(blank=True)
    structured_results = models.JSONField(default=list, blank=True)
    page_count = models.PositiveIntegerField(blank=True, null=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(blank=True, null=True)

    @property
    def effective_text(self) -> str:
        return self.reviewed_text if self.ocr_reviewed and self.reviewed_text else self.extracted_text

    @property
    def ocr_status_label(self) -> str:
        if self.status == self.Status.FAILED:
            if self.ocr_warning and 'unavailable' in self.ocr_warning.lower():
                return 'OCR unavailable'
            if self.source_format in {
                self.SourceFormat.JPG,
                self.SourceFormat.PNG,
                self.SourceFormat.WEBP,
            } or self.ocr_warning:
                return 'OCR failed'
            return 'Not used'
        if not self.ocr_used:
            return 'Not used'
        if self.ocr_reviewed:
            return 'OCR completed'
        if self.ocr_warning and 'manual review is required' in self.ocr_warning.lower():
            return 'Manual review required'
        if self.ocr_warning:
            return 'OCR completed with warnings'
        return 'OCR completed'

    class Meta:
        ordering = ['-uploaded_at', '-pk']

    def __str__(self):
        return self.original_filename
