from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from report_analyzer.models import HealthReport
from report_analyzer.storage import UnsafeStoragePath, delete_storage_file, resolve_storage_path


def cleanup_expired_reports(*, dry_run: bool, now=None) -> dict[str, int]:
    retention_days = settings.REPORT_RETENTION_DAYS
    if retention_days <= 0:
        raise ValueError('Report retention is disabled.')

    current_time = now or timezone.now()
    cutoff = current_time - timedelta(days=retention_days)
    candidate_ids = (
        HealthReport.objects.exclude(status=HealthReport.Status.PROCESSING)
        .filter(uploaded_at__lt=cutoff)
        .order_by('pk')
        .values_list('pk', flat=True)
    )
    counts = {'eligible': 0, 'deleted': 0, 'errors': 0}

    for report_id in candidate_ids.iterator():
        if dry_run:
            report = (
                HealthReport.objects.filter(pk=report_id)
                .only('pk', 'file', 'status', 'uploaded_at')
                .first()
            )
            if report is None:
                continue
            try:
                if report.file.name:
                    resolve_storage_path(report.file.storage, report.file.name)
            except (OSError, UnsafeStoragePath):
                counts['errors'] += 1
                continue
            counts['eligible'] += 1
            continue

        try:
            with transaction.atomic():
                report = (
                    HealthReport.objects.select_for_update()
                    .filter(
                        pk=report_id,
                        uploaded_at__lt=cutoff,
                    )
                    .exclude(status=HealthReport.Status.PROCESSING)
                    .only('pk', 'file', 'status', 'uploaded_at')
                    .first()
                )
                if report is None:
                    continue
                if report.file.name:
                    delete_storage_file(report.file.storage, report.file.name)
                report.delete()
            counts['eligible'] += 1
            counts['deleted'] += 1
        except (OSError, UnsafeStoragePath):
            counts['errors'] += 1

    return counts
