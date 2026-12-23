import hashlib
import uuid

from django.conf import settings
from django.db import models

from .storage import PrivateReportStorage

private_report_storage = PrivateReportStorage()


def report_upload_path(instance, _filename):
    user_directory = hashlib.sha256(str(instance.user_id).encode('utf-8')).hexdigest()
    return f'{user_directory}/{uuid.uuid4().hex}.pdf'


class HealthReport(models.Model):
    class Status(models.TextChoices):
        UPLOADED = 'uploaded', 'Uploaded'
        PROCESSING = 'processing', 'Processing'
        PROCESSED = 'processed', 'Processed'
        FAILED = 'failed', 'Failed'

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
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.UPLOADED,
    )
    extracted_text = models.TextField(blank=True)
    page_count = models.PositiveIntegerField(blank=True, null=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(blank=True, null=True)

    class Meta:
        ordering = ['-uploaded_at', '-pk']

    def __str__(self):
        return self.original_filename
