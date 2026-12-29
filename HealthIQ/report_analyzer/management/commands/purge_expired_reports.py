from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from report_analyzer.services.retention import cleanup_expired_reports


class Command(BaseCommand):
    help = 'Remove expired private reports and their metadata.'

    def add_arguments(self, parser):
        operation = parser.add_mutually_exclusive_group(required=True)
        operation.add_argument(
            '--dry-run',
            action='store_true',
            help='Report eligible counts without deleting files or records.',
        )
        operation.add_argument(
            '--confirm',
            action='store_true',
            help='Perform cleanup (production only).',
        )

    def handle(self, *args, **options):
        if settings.REPORT_RETENTION_DAYS <= 0:
            raise CommandError(
                'Report retention is disabled; set DJANGO_REPORT_RETENTION_DAYS '
                'to a positive value.'
            )
        if options['confirm'] and settings.ENVIRONMENT != 'production':
            raise CommandError(
                'Destructive retention cleanup is allowed only in production.'
            )

        counts = cleanup_expired_reports(dry_run=options['dry_run'])
        if options['dry_run']:
            self.stdout.write(
                self.style.WARNING(
                    f"Dry run: {counts['eligible']} expired reports are eligible; "
                    f"{counts['errors']} could not be safely inspected. "
                    'No files or records were deleted.'
                )
            )
        else:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Deleted {counts['deleted']} expired reports; "
                    f"{counts['errors']} could not be safely removed."
                )
            )
